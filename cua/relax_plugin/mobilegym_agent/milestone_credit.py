"""Group-relative Milestone Segment Credit and Zero-Diff Loop Pruning.

Operates strictly on top of repaired group outcomes (r_i in {0, 1}):
1. Extract canonical net business milestones M* shared across the group's
   repaired-verifier true successes (write-atom intersection + verified
   source-app read milestones for read-then-write tasks).
2. On true-1 trajectories (A_i > 0): prune zero-diff route revisit loops,
   write-and-undo self-cancellations, wrong-app excursions, duplicate dead
   actions, and protocol/tool errors to 0.0 so detours are not reinforced.
3. On 0 trajectories (A_j < 0): shield clean preparatory segments that achieve
   and retain true milestones in M* to 0.0 while keeping full negative
   advantage A_j < 0 on dirty writes, detours, and failing culprit segments.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from mobilegym_agent.rollout_records import atomic_json, read_rollout_row


READ_TOOL = re.compile(r"__.*(?:search|list|get|read|detail|query|lookup|find)")
SYSTEM_APPS = {"", "home", "desktop", "launcher", "system"}
ROOT_PATHS = {"", "/", "/home", "/index", "/list", "/main", "/chats"}
OPAQUE_KEYS = {
    "id", "key", "createdAt", "updatedAt", "lastActiveAt", "timestamp", "_order",
}
TRIVIAL_INSERT_DEFAULTS = {
    ("listId", "inbox"),
    ("priority", "none"),
    ("quadrant", 4),
    ("enabled", True),
    ("allDay", False),
    ("completed", False),
    ("archived", False),
    ("pinned", False),
    ("starred", False),
}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _short_digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[:16]


def _norm_value(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFKC", value).strip()
    if isinstance(value, list):
        return [_norm_value(v) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _norm_value(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if str(k) not in OPAQUE_KEYS
        }
    return value


def _norm_route(route: dict[str, Any] | None) -> tuple[str, str]:
    if not isinstance(route, dict):
        return ("", "/")
    app = str(route.get("app") or "").strip().lower()
    path = str(route.get("path") or "/").strip()
    if not path:
        path = "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return (app, path)


def _is_detail_route(app: str, path: str) -> bool:
    return bool(app) and app not in SYSTEM_APPS and path not in ROOT_PATHS


class MilestoneRecorder:
    """Lightweight per-step state-diff & route recorder for training rollouts."""

    def __init__(self, task_id: str, apps: list[str] | tuple[str, ...]):
        self.task_id = str(task_id)
        self.apps = sorted({str(a).strip().lower() for a in (apps or ()) if str(a).strip()})
        self._by_step: dict[int, dict[str, Any]] = {}

    def record(self, record: Any, result: dict[str, Any], request_id: str | None) -> None:
        feedback = result.get("feedback") or {}
        ok = bool(feedback.get("ok"))
        call = record.call
        tool = str(call.name) if call is not None else "protocol"
        args = dict(call.arguments or {}) if call is not None else {}
        action = str(args.get("action") or "").lower() if tool == "mobile_use" else tool
        changes = list(result.get("turn_changes") or [])
        read_sig = None
        if ok and tool != "mobile_use" and READ_TOOL.search(tool) and feedback.get("output"):
            read_sig = f"{tool}:{_short_digest(feedback['output'])}"
        self._by_step[int(record.step)] = {
            "step": int(record.step),
            "request_id": request_id,
            "ok": ok,
            "tool": tool,
            "action": action,
            "arg_sig": _short_digest([tool, args]),
            "ui_effect": str((result.get("obs") or {}).get("ui_effect") or record.ui_effect or "none"),
            "route_before": dict(record.route_before or {}),
            "route_after": dict(record.route_after or {}),
            "changes": changes,
            "read_sig": read_sig,
        }

    def finalize(self, trace: list[Any], turn_records: list[dict[str, Any]]) -> None:
        """Fill in any parse-error turns where episode.step() was not reached."""
        for idx, rec in enumerate(trace):
            step_num = int(rec.step)
            if step_num in self._by_step:
                continue
            req_id = turn_records[idx].get("relax_request_id") if idx < len(turn_records) else None
            ok = bool(getattr(rec.feedback, "ok", False)) if rec.feedback is not None else False
            call = getattr(rec, "call", None)
            tool = str(call.name) if call is not None else "protocol"
            args = dict(call.arguments or {}) if call is not None else {}
            action = str(args.get("action") or "").lower() if tool == "mobile_use" else tool
            self._by_step[step_num] = {
                "step": step_num,
                "request_id": req_id,
                "ok": ok,
                "tool": tool,
                "action": action,
                "arg_sig": _short_digest([tool, args]),
                "ui_effect": str(getattr(rec, "ui_effect", None) or "none"),
                "route_before": dict(getattr(rec, "route_before", None) or {}),
                "route_after": dict(getattr(rec, "route_after", None) or {}),
                "changes": [],
                "read_sig": None,
            }

    def write(self, path: Path) -> int:
        steps = [self._by_step[k] for k in sorted(self._by_step)]
        atomic_json(path, {"task_id": self.task_id, "apps": self.apps, "steps": steps})
        return len(steps)


def _write_atoms_from_net(
    first_before: dict[tuple[str, str], Any],
    curr_after: dict[tuple[str, str], Any],
) -> tuple[set[str], set[str], str]:
    """Return (milestone_atoms, write_apps, net_state_digest) at the current step."""
    atoms: set[str] = set()
    write_apps: set[str] = set()
    active_state: list[tuple[str, str, Any]] = []

    for pk in sorted(curr_after):
        init_val = first_before[pk]
        curr_val = curr_after[pk]
        if _canonical(init_val) == _canonical(curr_val):
            continue
        path, key = pk
        app = path.split(".", 1)[0].strip().lower()
        if app:
            write_apps.add(app)
        active_state.append((path, key, _norm_value(curr_val)))

        if init_val is None and isinstance(curr_val, dict):
            clean = _norm_value(curr_val)
            field_atoms: set[str] = set()
            if path == "clock.alarms" and "hour" in clean and "minute" in clean:
                field_atoms.add(_canonical(["insert_field", path, "alarm_time", f"{clean['hour']}:{clean['minute']}"]))
            for field, val in clean.items():
                if path == "clock.alarms" and field in {"hour", "minute"}:
                    continue
                if val in (None, "", [], {}) or (
                    isinstance(val, Hashable) and (field, val) in TRIVIAL_INSERT_DEFAULTS
                ):
                    continue
                field_atoms.add(_canonical(["insert_field", path, field, val]))
            if field_atoms:
                atoms.update(field_atoms)
            else:
                atoms.add(_canonical(["insert_entity", path, clean]))
        elif isinstance(init_val, dict) and isinstance(curr_val, dict):
            clean_init = _norm_value(init_val)
            clean_curr = _norm_value(curr_val)
            for field in sorted(clean_init.keys() | clean_curr.keys()):
                if _canonical(clean_init.get(field)) != _canonical(clean_curr.get(field)):
                    atoms.add(_canonical(["update_field", path, key, field, clean_curr.get(field)]))
        elif init_val is not None and curr_val is None:
            atoms.add(_canonical(["delete_entity", path, key]))
        else:
            atoms.add(_canonical(["set_value", path, key, _norm_value(curr_val)]))

    return atoms, write_apps, _short_digest(active_state)


def _build_timeline(packet: dict[str, Any]) -> dict[str, Any]:
    steps = packet.get("steps") or []
    task_apps = {str(a).strip().lower() for a in (packet.get("apps") or ()) if str(a).strip()}

    first_before: dict[tuple[str, str], Any] = {}
    curr_after: dict[tuple[str, str], Any] = {}
    read_set: set[str] = set()

    routes: list[tuple[str, str]] = []
    db_digests: list[str] = []
    read_digests: list[str] = []
    step_write_atoms: list[set[str]] = []
    step_read_tokens: list[set[tuple[str, str]]] = []
    all_write_apps: set[str] = set()

    r0 = _norm_route(steps[0].get("route_before")) if steps else ("", "/")
    routes.append(r0)
    db_digests.append(_short_digest([]))
    read_digests.append(_short_digest([]))

    for step in steps:
        for ch in step.get("changes") or ():
            pk = (str(ch.get("path") or ""), str(ch.get("key") or "__scalar__"))
            if pk not in first_before:
                first_before[pk] = ch.get("before")
            curr_after[pk] = ch.get("after")

        atoms, w_apps, db_dig = _write_atoms_from_net(first_before, curr_after)
        all_write_apps.update(w_apps)
        step_write_atoms.append(atoms)
        db_digests.append(db_dig)

        tokens: set[tuple[str, str]] = set()
        read_sig = step.get("read_sig")
        if isinstance(read_sig, str) and read_sig:
            read_set.add(read_sig)
            tool_app = read_sig.split("__", 1)[0].strip().lower()
            if tool_app:
                tokens.add((tool_app, f"tool:{read_sig}"))
        r_after = _norm_route(step.get("route_after"))
        if _is_detail_route(*r_after):
            tokens.add((r_after[0], f"route:{r_after[1]}"))
        step_read_tokens.append(tokens)
        routes.append(r_after)
        read_digests.append(_short_digest(sorted(read_set)))

    return {
        "steps": steps,
        "task_apps": task_apps,
        "routes": routes,               # length T + 1 (index 0 is before step 1; index t is after step t)
        "db_digests": db_digests,       # length T + 1
        "read_digests": read_digests,   # length T + 1
        "write_atoms": step_write_atoms,  # length T (index t-1 is after step t)
        "read_tokens": step_read_tokens,  # length T
        "terminal_write_atoms": step_write_atoms[-1] if step_write_atoms else set(),
        "write_apps": all_write_apps,
    }


def _detect_detours(timeline: dict[str, Any]) -> dict[int, str]:
    """Identify 1-indexed step numbers that are errors, wrong-app excursions, or zero-diff loops."""
    steps = timeline["steps"]
    T = len(steps)
    if T == 0:
        return {}
    task_apps = timeline["task_apps"]
    routes = timeline["routes"]
    db_digests = timeline["db_digests"]
    read_digests = timeline["read_digests"]

    pruned: dict[int, str] = {}

    # 1. Zero-diff revisit loops & write-then-undo self-cancellation loops:
    # Scan intervals (a, b] with 0 <= a < b <= T, b - a >= 2 where state at b
    # returns to exact (route, net_db, read_set) of a.
    a = 0
    while a <= T - 2:
        seen_up_to_a = set(routes[: a + 1])
        matched_b = None
        matched_reason = None
        for b in range(T, a + 1, -1):
            if (
                routes[b] == routes[a]
                and db_digests[b] == db_digests[a]
                and read_digests[b] == read_digests[a]
            ):
                had_db_excursion = any(db_digests[k] != db_digests[a] for k in range(a + 1, b))
                had_route_excursion = any(routes[k] != routes[a] for k in range(a + 1, b))
                if had_db_excursion:
                    matched_b = b
                    matched_reason = "undo_loop"
                    break
                if had_route_excursion:
                    excursion_routes = set(routes[a + 1 : b + 1])
                    all_outside_task = bool(task_apps) and all(
                        r[0] not in task_apps for r in routes[a + 1 : b] if r[0] not in SYSTEM_APPS
                    ) and any(r[0] not in SYSTEM_APPS for r in routes[a + 1 : b])
                    if all_outside_task:
                        matched_b = b
                        matched_reason = "wrong_app_loop"
                        break
                    if excursion_routes.issubset(seen_up_to_a):
                        matched_b = b
                        matched_reason = "revisit_loop"
                        break
        if matched_b is not None and matched_reason is not None:
            for step_idx in range(a + 1, matched_b + 1):
                pruned.setdefault(step_idx, matched_reason)
            a = matched_b
        else:
            a += 1

    # 2. Per-step errors, wrong-app steps, and consecutive duplicate dead actions:
    for idx, step in enumerate(steps, start=1):
        if not step.get("ok", False):
            pruned[idx] = "error_turn"
            continue
        r_after = routes[idx]
        if (
            task_apps
            and r_after[0] not in SYSTEM_APPS
            and r_after[0] not in task_apps
            and db_digests[idx] == db_digests[idx - 1]
            and read_digests[idx] == read_digests[idx - 1]
        ):
            pruned.setdefault(idx, "wrong_app")
            continue
        if idx >= 2:
            prev = steps[idx - 2]
            if (
                prev.get("ok", False)
                and step.get("arg_sig") == prev.get("arg_sig")
                and routes[idx] == routes[idx - 1] == routes[idx - 2]
                and db_digests[idx] == db_digests[idx - 1]
                and read_digests[idx] == read_digests[idx - 1]
                and step.get("action") not in {"scroll", "swipe"}
            ):
                pruned.setdefault(idx, "duplicate_dead_action")

    return pruned


def compute_group_turn_advantages(
    timelines: list[dict[str, Any] | None],
    outcomes: list[float | None],
    advantages: list[float],
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Compute per-request_id adjusted advantages for one mixed group after verifier repair."""
    succ_indices = [i for i, r in enumerate(outcomes) if r == 1 and timelines[i] is not None]
    fail_indices = [i for i, r in enumerate(outcomes) if r == 0 and timelines[i] is not None]

    per_session_requests: list[dict[str, float]] = [{} for _ in timelines]
    if not succ_indices:
        return per_session_requests, {"active": False, "reason": "no_success_timeline"}

    # 1. Extract common write milestones across ALL repaired-true-1 trajectories,
    #    and acceptable write universe across ANY repaired-true-1 trajectory.
    succ_write_sets = [timelines[i]["terminal_write_atoms"] for i in succ_indices]
    common_write_milestones: set[str] = set.intersection(*succ_write_sets) if succ_write_sets else set()
    allowed_write_atoms: set[str] = set.union(*succ_write_sets) if succ_write_sets else set()

    # 2. Extract read-only source-app milestones (apps in task.apps that have zero writes
    #    in true successes, where every true success obtained at least one read token).
    task_apps = set().union(*(timelines[i]["task_apps"] for i in succ_indices))
    succ_write_apps = set().union(*(timelines[i]["write_apps"] for i in succ_indices))
    candidate_read_apps = task_apps - succ_write_apps
    verified_read_tokens_by_app: dict[str, set[str]] = {}
    for app in sorted(candidate_read_apps):
        per_succ_tokens = [
            {tok for step_toks in timelines[i]["read_tokens"] for a, tok in step_toks if a == app}
            for i in succ_indices
        ]
        if per_succ_tokens and all(per_succ_tokens):
            verified_read_tokens_by_app[app] = set.union(*per_succ_tokens)

    total_milestones = len(common_write_milestones) + len(verified_read_tokens_by_app)
    session_audits: dict[str, Any] = {}
    pruned_succ_turns = 0
    total_succ_turns = 0
    shielded_fail_turns = 0
    total_fail_turns = 0

    # 3. Operation A on true-1 trajectories: prune detours/errors to 0.0.
    for i in succ_indices:
        tl = timelines[i]
        steps = tl["steps"]
        T = len(steps)
        total_succ_turns += T
        if T == 0 or advantages[i] <= 0:
            continue
        detours = _detect_detours(tl)
        # Never prune the final terminating step if it succeeded, and keep at least one turn > 0.
        if steps[-1].get("ok", False) and steps[-1].get("action") in {"terminate", "complete", "answer", "finish"}:
            detours.pop(T, None)
        if len(detours) >= T:
            detours.pop(T, None)

        overrides: dict[str, float] = {}
        for idx, step in enumerate(steps, start=1):
            req_id = step.get("request_id")
            if idx in detours and req_id:
                overrides[req_id] = 0.0
                pruned_succ_turns += 1
        per_session_requests[i] = overrides
        session_audits[str(i)] = {
            "outcome": 1,
            "steps": T,
            "pruned_steps": {str(k): v for k, v in sorted(detours.items())},
        }

    # 4. Operation B on failed-0 trajectories: shield clean milestone-achieving segments to 0.0.
    for j in fail_indices:
        tl = timelines[j]
        steps = tl["steps"]
        T = len(steps)
        total_fail_turns += T
        if T == 0 or advantages[j] >= 0 or total_milestones == 0:
            continue

        detours = _detect_detours(tl)
        terminal_writes_j = tl["terminal_write_atoms"]

        # Track cumulative achieved milestones & dirty writes at each step 1..T
        achieved_at_end: set[str] = (terminal_writes_j & common_write_milestones).copy()
        for app, valid_toks in verified_read_tokens_by_app.items():
            if any(a == app and tok in valid_toks for step_toks in tl["read_tokens"] for a, tok in step_toks):
                achieved_at_end.add(f"source_read:{app}")

        if not achieved_at_end:
            session_audits[str(j)] = {"outcome": 0, "steps": T, "shielded_steps": []}
            continue

        seen_milestones: set[str] = set()
        seen_writes: set[str] = set()
        dirty_steps: set[int] = set()
        milestone_steps: list[int] = []

        for idx in range(1, T + 1):
            curr_writes = tl["write_atoms"][idx - 1]
            new_writes = curr_writes - seen_writes
            seen_writes |= curr_writes

            # A step is a dirty write if it introduces an unrecovered write atom outside allowed_write_atoms.
            unrecovered_dirty = {
                w for w in new_writes
                if w not in allowed_write_atoms and w in terminal_writes_j
            }
            if unrecovered_dirty:
                dirty_steps.add(idx)

            newly_hit: set[str] = set()
            for w in new_writes & common_write_milestones:
                if w in achieved_at_end and w not in seen_milestones:
                    newly_hit.add(w)
            for app, tok in tl["read_tokens"][idx - 1]:
                m_key = f"source_read:{app}"
                if (
                    app in verified_read_tokens_by_app
                    and tok in verified_read_tokens_by_app[app]
                    and m_key in achieved_at_end
                    and m_key not in seen_milestones
                ):
                    newly_hit.add(m_key)

            seen_milestones |= newly_hit
            if newly_hit and idx not in dirty_steps and idx not in detours:
                milestone_steps.append(idx)

        shielded_indices: set[int] = set()
        for m_step in milestone_steps:
            # Segment starts after the most recent dirty write or previous milestone step.
            prev_dirty = max((d for d in dirty_steps if d < m_step), default=0)
            prev_ms = max((m for m in milestone_steps if m < m_step), default=0)
            seg_start = max(prev_dirty, prev_ms) + 1
            for s_idx in range(seg_start, m_step + 1):
                if s_idx not in detours and s_idx not in dirty_steps:
                    shielded_indices.add(s_idx)

        # Final Culprit Guard: a failed trajectory (r_j == 0) must keep at least one turn < 0.
        if len(shielded_indices) >= T:
            shielded_indices.discard(T)

        overrides = {}
        for s_idx in sorted(shielded_indices):
            req_id = steps[s_idx - 1].get("request_id")
            if req_id:
                overrides[req_id] = 0.0
                shielded_fail_turns += 1
        per_session_requests[j] = overrides
        session_audits[str(j)] = {
            "outcome": 0,
            "steps": T,
            "achieved_milestones": len(achieved_at_end),
            "total_milestones": total_milestones,
            "dirty_steps": sorted(dirty_steps),
            "shielded_steps": sorted(shielded_indices),
        }

    summary = {
        "active": True,
        "write_milestones": len(common_write_milestones),
        "read_milestones": len(verified_read_tokens_by_app),
        "total_milestones": total_milestones,
        "pruned_succ_turns": pruned_succ_turns,
        "total_succ_turns": total_succ_turns,
        "shielded_fail_turns": shielded_fail_turns,
        "total_fail_turns": total_fail_turns,
        "sessions": session_audits,
    }
    return per_session_requests, summary


def apply_milestone_credit(
    run_dir: Path,
    sessions: list[dict[str, dict[str, Any]]],
    outcomes: list[float | None],
    advantages: list[float],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Entry point called from advantage._compute_group after repair_group."""
    timelines: list[dict[str, Any] | None] = []
    session_ids: list[str] = []
    owner_counts: list[Counter] = []

    for session in sessions:
        first = next(iter(session.values()))
        sid = str(first["session_id"])
        session_ids.append(sid)
        owners = Counter(
            turn.get("request_id")
            for meta in session.values()
            for turn in meta.get("agentic_trace", {}).get("turns", ())
            if turn.get("request_id") and turn.get("response_length", 0) > 0
        )
        owner_counts.append(owners)
        packet = read_rollout_row(run_dir / "milestone_credit/evidence" / f"{sid}.json")
        timelines.append(_build_timeline(packet) if packet else None)

    per_session_overrides, report = compute_group_turn_advantages(timelines, outcomes, advantages)

    output: list[dict[str, Any]] = []
    applied_turns = 0
    for session, advantage, owners, overrides in zip(
        sessions, advantages, owner_counts, per_session_overrides, strict=True
    ):
        valid_overrides = {
            req_id: val for req_id, val in overrides.items() if owners.get(req_id, 0) == 1
        }
        applied_turns += len(valid_overrides)
        exports: dict[str, Any] = {}
        for name, meta in session.items():
            turns = meta.get("agentic_trace", {}).get("turns", ())
            ids = [turn.get("request_id") for turn in turns]
            if valid_overrides and any(key in valid_overrides for key in ids):
                exports[name] = [valid_overrides.get(key, advantage) for key in ids]
            else:
                exports[name] = advantage
        output.append(exports)

    audit_summary = {k: v for k, v in report.items() if k != "sessions"}
    audit_summary["applied_turns"] = applied_turns
    try:
        group_hash = hashlib.sha256(_canonical(session_ids).encode("utf-8")).hexdigest()
        atomic_json(
            run_dir / "milestone_credit/groups" / f"{group_hash}.json",
            {"session_ids": session_ids, "outcomes": outcomes, **report, "applied_turns": applied_turns},
        )
    except OSError:
        pass
    return output, audit_summary
