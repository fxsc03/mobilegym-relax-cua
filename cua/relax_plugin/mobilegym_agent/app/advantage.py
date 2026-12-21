"""Group-relative advantage for MobileGym++ sessions (``--agentic-custom-advantage-path``).

Relax calls ``compute_advantages`` once per complete Runtime Group (= one task's
n_samples_per_prompt sessions) with ``[{export_name: metadata}, ...]``, one dict per session.
Every export of a session carries the same trajectory ``outcome`` (0/1, or None on env_error).

GRPO: z-score the outcomes of the valid sessions in the group and broadcast each session's
value to all of its exports. Groups with fewer than two valid sessions, or all-0 / all-1
groups, get advantage 0. Sessions with env_error get 0 and are left out of the group
statistics. The M1 dynamic filter subsequently drops incomplete and homogeneous groups.

MOBILEGYM_RUN_DIR set -> one row per group appended to ``<run_dir>/groups.jsonl``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _session_outcome(exports: dict[str, dict[str, Any]]) -> float | None:
    outcomes = {metadata.get("outcome") for metadata in exports.values()}
    if len(outcomes) != 1:
        raise ValueError(f"exports of one session disagree on outcome: {sorted(map(str, outcomes))}")
    outcome = outcomes.pop()
    return None if outcome is None else float(outcome)


def group_advantages(outcomes: list[float | None]) -> tuple[list[float], bool]:
    valid = [value for value in outcomes if value is not None]
    if len(valid) < 2:
        return [0.0] * len(outcomes), False
    mean = sum(valid) / len(valid)
    std = (sum((value - mean) ** 2 for value in valid) / len(valid)) ** 0.5
    if std < 1e-8:
        return [0.0] * len(outcomes), False
    return [0.0 if value is None else (value - mean) / (std + 1e-6) for value in outcomes], True


def compute_advantages(sessions: list[dict[str, dict[str, Any]]]):
    repair_enabled = os.environ.get("MOBILEGYM_REPAIR") == "1"
    milestone_enabled = os.environ.get("MOBILEGYM_MILESTONE_CREDIT") == "1"
    if (repair_enabled or milestone_enabled) and all(
        m.get("rollout_mode", "train") == "train" for exports in sessions for m in exports.values()
    ):
        import asyncio
        review = asyncio.to_thread(_compute_group, sessions, repair_enabled, milestone_enabled)
        if repair_enabled and os.environ.get("MOBILEGYM_REPAIR_GPU"):
            from relax.agentic.pipeline.runtime import finish_before_cancellation
            # The sync actor can reclaim this GPU only after in-flight reviews release it.
            return finish_before_cancellation(review, "mobilegym-shared-gpu-review")
        return review
    return _compute_group(sessions, False, False)


def _compute_group(sessions, repair_enabled, milestone_enabled=False):
    if any(not exports for exports in sessions):
        raise ValueError("every MobileGym session must export at least one committed turn")
    outcomes = [_session_outcome(exports) for exports in sessions]
    audit = {}
    if repair_enabled:
        from mobilegym_agent.repair import repair_group
        outcomes, audit = repair_group(sessions, outcomes, Path(os.environ["MOBILEGYM_RUN_DIR"]))
    advantages, valid = group_advantages(outcomes)
    turn_values = None
    turn_audit = None
    milestone_audit = None
    if milestone_enabled and valid and all(reward in (0, 1) for reward in outcomes):
        from mobilegym_agent.milestone_credit import apply_milestone_credit

        try:
            turn_values, milestone_audit = apply_milestone_credit(
                Path(os.environ["MOBILEGYM_RUN_DIR"]), sessions, outcomes, advantages
            )
        except Exception as exc:  # noqa: BLE001 - never crash a multi-hour run on credit diagnostics
            milestone_audit = {"active": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    elif repair_enabled and os.environ.get("MOBILEGYM_TURN_CREDIT") == "1" and valid and all(
        reward in (0, 1) for reward in outcomes
    ):
        from mobilegym_agent.turn_credit import apply_credit

        turn_values, turn_audit = apply_credit(Path(os.environ["MOBILEGYM_RUN_DIR"]), sessions, advantages)

    run_dir = os.environ.get("MOBILEGYM_RUN_DIR", "").strip()
    if run_dir:
        first = next(iter(sessions[0].values()))
        row = {
            "run_id": os.environ.get("MOBILEGYM_RUN_ID", ""),
            "task_id": first.get("task_id"),
            "start_mode": first.get("start_mode", "original"),
            "mode": first.get("rollout_mode", "train"),
            "session_ids": [next(iter(exports.values())).get("session_id") for exports in sessions],
            "rewards": outcomes,
            "valid": valid,
            "advantages": [round(value, 6) for value in advantages],
            **({"repair": audit} if audit else {}),
            **({"turn_credit": turn_audit} if turn_audit is not None else {}),
            **({"milestone_credit": milestone_audit} if milestone_audit is not None else {}),
            "exports": [len(exports) for exports in sessions],
            "n_env_error": sum(value is None for value in outcomes),
            "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        }
        try:
            with open(Path(run_dir) / "groups.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass  # diagnostics must never break a training step

    if repair_enabled or milestone_enabled:
        if turn_values is None:
            turn_values = [{name: advantage for name in exports}
                           for exports, advantage in zip(sessions, advantages)]
        return [{name: {"advantage": advantage, "reward": reward} for name, advantage in exports.items()}
                for exports, reward in zip(turn_values, outcomes)]
    return [{name: advantage for name in exports} for exports, advantage in zip(sessions, advantages)]
