"""ClearML scalar profile for comparison with train-05-dapo-full-r1."""

import json
import os
import time
from datetime import datetime
from numbers import Real
from pathlib import Path
from statistics import fmean

from mobilegym_agent.rollout_records import atomic_json, read_rollout_row


SCHEMA = Path(__file__).resolve().parents[2] / "configs/train-05-dapo-scalars.json"


def read_records(path):
    if not path.exists():
        return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n") and line.strip()]


def session_rows(run, ids):
    rows = []
    for sid in set(ids):
        path = run / "rollouts" / f"{sid}.json"
        row = read_rollout_row(path)
        if row is None:
            return []
        rows.append(row)
    return rows


def diagnostics(rows):
    if not rows:
        return {}
    values = {
        "max_steps_sessions": sum(row["stop_reason"] == "MAX_STEPS" for row in rows),
        "ctx_exceeded_sessions": sum(row["stop_reason"] == "context_length_exceeded" for row in rows),
    }
    for key in ("over_4000_char_turns", "think_runaway_turns"):
        if all(key in row for row in rows):
            values[key] = sum(row[key] for row in rows)
    return values


def eval_metrics(payload, record):
    run = Path(os.environ["MOBILEGYM_RUN_DIR"])
    ids = [s.metadata.get("session_id") for s in payload["samples"]]
    rows = session_rows(run, ids) if all(ids) else []
    metrics = {
        "tasks": sum(n > 0 for n in record["observed_per_task"].values()),
        "sessions": len(payload["rewards"]),
        "passed": sum(r == 1 for s, r in zip(payload["samples"], payload["rewards"]) if not s.metadata.get("env_error")),
        "env_errors": sum(bool(s.metadata.get("env_error")) or r is None for s, r in zip(payload["samples"], payload["rewards"])),
        "heldout_pass_rate": round(record["metrics"]["eval/heldout128/heldout_acc"], 4),
        **diagnostics(rows),
    }
    if rows:
        ends = [datetime.fromisoformat(r["finished_at"]).timestamp() for r in rows]
        metrics["wall_s"] = round(max(ends) - min(t - r["wallclock_s"] for t, r in zip(ends, rows)), 1)
    return {f"mobilegym_heldout/{k}": v for k, v in metrics.items()}


def log_train(rollout_id, args, samples, extra, rollout_time):
    if os.environ.get("MOBILEGYM_REPAIR") == "1":
        from mobilegym_agent.repair import log_metrics
        log_metrics(rollout_id, args, samples, extra, rollout_time)

    run = Path(os.environ["MOBILEGYM_RUN_DIR"])
    ids = [s.session_id or s.metadata.get("session_id") for s in samples]
    selected = set(ids)
    groups = [g for g in read_records(run / "groups.jsonl")
              if g.get("mode") == "train" and not selected.isdisjoint(g["session_ids"])]
    if not groups:
        return False
    advantages = {sid: adv for g in groups for sid, adv in zip(g["session_ids"], g["advantages"])}
    rows = session_rows(run, advantages)
    values = {"groups": len(groups), "effective_group_ratio": round(fmean(g["valid"] for g in groups), 4)}
    if os.environ.get("MOBILEGYM_PASSRATE_EMA") == "1":
        attempts = [json.loads(path.read_text()) for path in
                    (run / "passrate/groups").glob(f"{rollout_id:05d}-*.json")]
        accepted = sum(a["accepted"] for a in attempts)
        if accepted != len(groups):
            raise ValueError("M1 journal does not match the groups transferred to training")
        values.update(groups=len(attempts), effective_group_ratio=round(accepted / len(attempts), 4))
        ids_attempted = [sid for a in attempts for sid in a["session_ids"]]
        rows = [row for sid in ids_attempted
                if (row := read_rollout_row(run / "rollouts" / f"{sid}.json")) is not None]
        values.update(sessions=len(ids_attempted), env_errors=len(ids_attempted) - len(rows))
    if rows:
        scored = [r["reward"] for r in rows if r["env_error"] is None and r["reward"] is not None]
        if os.environ.get("MOBILEGYM_GROUP_REPAIR") == "1":
            scored = [v for a in attempts for v in a["rewards"] if v is not None]
        values.update(sessions=values.get("sessions", len(rows)),
                      env_errors=values.get("env_errors", 0) + sum(r["env_error"] is not None for r in rows),
                      mean_agent_steps=round(fmean(r["steps"] for r in rows), 4), **diagnostics(rows))
        if scored:
            values["train_pass_rate"] = round(fmean(scored), 4)
    metrics = {f"mobilegym/{k}": v for k, v in values.items()}
    tokens = sum(s.effective_response_length for s in samples)
    if tokens and all(sid in advantages for sid in ids):
        def _zero_tokens_for_sample(s, sid):
            adv = getattr(s, "custom_advantage", None)
            if isinstance(adv, list):
                mask = getattr(s, "loss_mask", None)
                if isinstance(mask, list) and len(mask) == len(adv):
                    return sum(1 for a, m in zip(adv, mask) if m and a == 0)
                return sum(1 for a in adv if a == 0)
            return s.effective_response_length if advantages[sid] == 0 else 0

        zero_tokens = sum(_zero_tokens_for_sample(s, sid) for s, sid in zip(samples, ids))
        metrics["train/zero_adv_token_fraction"] = zero_tokens / tokens
    if os.environ.get("MOBILEGYM_MILESTONE_CREDIT") == "1":
        mc_groups = [g["milestone_credit"] for g in groups if isinstance(g.get("milestone_credit"), dict)]
        if mc_groups:
            tot_succ = sum(m.get("total_succ_turns", 0) for m in mc_groups)
            tot_fail = sum(m.get("total_fail_turns", 0) for m in mc_groups)
            pruned = sum(m.get("pruned_succ_turns", 0) for m in mc_groups)
            shielded = sum(m.get("shielded_fail_turns", 0) for m in mc_groups)
            try:
                atomic_json(
                    run / "milestone_credit/metrics" / f"step-{rollout_id + 1:03d}.json",
                    {
                        "groups": len(mc_groups),
                        "groups_with_milestones": sum(m.get("total_milestones", 0) > 0 for m in mc_groups),
                        "pruned_succ_turns": pruned,
                        "total_succ_turns": tot_succ,
                        "pruned_succ_ratio": round(pruned / tot_succ, 4) if tot_succ else 0.0,
                        "shielded_fail_turns": shielded,
                        "total_fail_turns": tot_fail,
                        "shielded_fail_ratio": round(shielded / tot_fail, 4) if tot_fail else 0.0,
                    },
                )
            except OSError:
                pass
    if extra is None:
        from relax.utils import tracking_utils
        tracking_utils.log(args, {**metrics, "rollout/step": rollout_id}, step_key="rollout/step")
    else:
        extra.update(metrics)
    return False


class ScalarProfile:
    def __init__(self, args):
        self.allowed = {f"{title}/{s}" for title, series in json.loads(SCHEMA.read_text()).items() for s in series}
        self.system_log = Path(os.environ["MOBILEGYM_RUN_DIR"]) / "metrics/system.jsonl"
        self.pool_target = args.rollout_batch_size * args.n_samples_per_prompt
        self.previous_end = 0.0

    def __call__(self, data, step):
        values = dict(data)
        if "eval/heldout128/astra_heldout_acc" in data:
            values["eval/heldout128_astra"] = data["eval/heldout128/astra_heldout_acc"]
        for source, name in (("actor_train_time", "actor_train_s"), ("train_time", "train_s"),
                             ("rollout_time", "rollout_s"), ("step_time", "step_wall_s")):
            if f"perf/{source}" in data:
                values[f"mobilegym/{name}"] = data[f"perf/{source}"]
        if "perf/step_time" in data:
            end = time.time()
            samples = [r for r in read_records(self.system_log) if self.previous_end < r["ts"] <= end]
            self.previous_end = end
            for key, name, fn in (("cpu_util", "cpu_util_mean", fmean), ("pool_alive", "pool_alive_mean", fmean),
                                  ("pool_alive", "pool_alive_max", max), ("pool_busy", "pool_busy_mean", fmean),
                                  ("mem_gb", "mem_gb_max", max), ("mem_ws_gb", "mem_ws_gb_max", max)):
                observed = [r[key] for r in samples if r.get(key) is not None]
                if observed:
                    values[f"mobilegym/{name}"] = round(fn(observed), 4)
            gpu = [fmean(r["gpu_util"]) for r in samples if r.get("gpu_util")]
            if gpu:
                values["mobilegym/gpu_util_mean"] = round(fmean(gpu), 4)
            if "mobilegym/pool_alive_mean" in values:
                values["mobilegym/pool_util"] = round(values["mobilegym/pool_alive_mean"] / self.pool_target, 4)
        for key, value in values.items():
            if key in self.allowed and isinstance(value, Real):
                yield key, value, step
