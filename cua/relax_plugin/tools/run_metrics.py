"""Per-step training record for a MobileGym Relax run (docs/specs/phase-1.md step 2.6).

    python3 run_metrics.py $RUN_DIR [--pool-target 256] [--clearml mobile_agent [--clearml-import-tensorboard]]

Writes <run_dir>/metrics/steps.jsonl, <run_dir>/metrics/eval.jsonl and <run_dir>/metrics/summary.md.
Idempotent: rerun at any time during or after training (the step still in progress is marked so).
--clearml PROJECT also reports the rows to the ClearML task named after the run (the one Relax's
--use-clearml created; a new task if there is none) under the titles ``mobilegym`` (per step) and
``mobilegym_heldout`` (per eval round); --clearml-import-tensorboard additionally copies every
tensorboard scalar, for runs that trained without ClearML.

Six records per step:
  effective_group_ratio  groups.jsonl (train): groups whose valid outcomes contain both 0 and 1
  train_pass_rate        rollouts/*.json (mode=train): mean reward over sessions without env_error
  heldout_pass_rate      rollouts/*.json (mode=eval), one value per eval round (eval.jsonl)
  step_wall_s            tensorboard perf/step_time (+ perf/rollout_time, perf/train_time)
  pool_*                 metrics/system.jsonl (tools/sysmon.py): phone-pool alive/busy, CPU
  gpu_util_mean          metrics/system.jsonl: nvidia-smi utilisation averaged over GPUs and samples

Steps are delimited by the wall time of each step's tensorboard event: step k covers
(end of step k-1, end of step k]. Training is synchronous (--max-staleness 0, colocate), so a
step's sessions and groups all finish inside its window; system samples after the last step
(eval, checkpoint save) are left out of the per-step table. An eval round is labelled with the
number of train steps completed before it (0 = before training), from Relax's eval group_id.
"""

from __future__ import annotations

import argparse
import ast
import bisect
import glob
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mobilegym_agent.rollout_records import read_rollout_row


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_tensorboard(run_dir: Path) -> dict[str, list[tuple[int, float, float]]]:
    """tag -> [(step, value, wall_time)] across all event files of the run."""

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    scalars: dict[str, list[tuple[int, float, float]]] = {}
    for path in sorted(glob.glob(str(run_dir / "tensorboard" / "**" / "events.out.tfevents.*"), recursive=True)):
        accumulator = EventAccumulator(path, size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags()["scalars"]:
            scalars.setdefault(tag, []).extend((event.step, event.value, event.wall_time) for event in accumulator.Scalars(tag))
    return {tag: sorted(values) for tag, values in scalars.items()}


def timestamp(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def window_index(ends: list[float], ts: float) -> int:
    """0-based step whose window (ends[k-1], ends[k]] holds ts; len(ends) = the step in progress."""

    return bisect.bisect_left(ends, ts)


def relax_args(log_path: Path) -> dict[str, Any]:
    """The first Relax argument dump in train.log as {name: value}, values parsed as Python literals
    where possible (the dump prints repr-like values; anything else stays a string)."""

    if not log_path.exists():
        return {}
    args, inside = {}, False
    with open(log_path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if "-- arguments --" in line:
                inside = True
            elif inside and "-- end of arguments --" in line:
                break
            elif inside and (match := re.match(r"^\s+(\S+) \.{3,} (.*)$", line)):
                try:
                    args[match[1]] = ast.literal_eval(match[2])
                except (ValueError, SyntaxError):
                    args[match[1]] = match[2]
    return args


def report_clearml(project: str, run_dir: Path, out_rows, eval_rows, scalars, import_tensorboard: bool, final: bool) -> str:
    """Report rows not reported before (state in metrics/clearml_reported.json), so reruns add no duplicates."""

    from clearml import Task

    run_name = run_dir.name
    state_path = run_dir / "metrics" / "clearml_reported.json"
    reported = set(json.loads(state_path.read_text())) if state_path.exists() else set()

    tasks = Task.get_tasks(project_name=project, task_name=f"^{run_name}$")
    if tasks:
        task = max(tasks, key=lambda item: item.data.created)
    else:
        task = Task.create(project_name=project, task_name=run_name, task_type=Task.TaskTypes.training)
    status = str(task.get_status())
    if status != "in_progress":
        task.mark_started(force=True)  # finished tasks reject new events; restored below
    if "config" not in (task.get_configuration_objects() or {}):
        # Runs without --use-clearml have no Relax args on the task; the ClearML plots read
        # rollout_batch_size etc. from the "config json" of the "config" object to map rollout ids
        # to train steps. Rebuild both objects the way Relax's ClearML adapter writes them.
        args = relax_args(run_dir / "train.log")
        if args:
            task.set_configuration_object("Hyperparameters", config_dict=args)
            config_json = json.dumps(args, ensure_ascii=False, indent=2, default=str)
            task.set_configuration_object("config", config_dict={"repo_root": "/opt/relax-src", "config json": config_json})
    clearml_logger = task.get_logger()
    for row in out_rows:
        if row["in_progress"] or f"step:{row['step']}" in reported:
            continue
        reported.add(f"step:{row['step']}")
        for name, value in row.items():
            if name not in {"step", "in_progress"} and isinstance(value, (int, float)) and not isinstance(value, bool):
                clearml_logger.report_scalar("mobilegym", name, value=value, iteration=row["step"])
    config_path = run_dir / "eval-config.json"
    paired = config_path.exists() and len(json.loads(config_path.read_text())["eval"]["datasets"]) > 1
    latest = max((row["after_step"] for row in eval_rows), default=None)
    for row in eval_rows:
        key = f"eval:{row['dataset']}:{row['after_step']}" if paired else f"eval:{row['after_step']}"
        if key in reported or (row["after_step"] == latest and not final):
            continue
        reported.add(key)
        title = f"mobilegym_heldout/{row['dataset']}" if paired else "mobilegym_heldout"
        for name in ("heldout_pass_rate", "heldout_pass_rate_astra", "passed", "sessions", "env_errors", "wall_s"):
            if row.get(name) is not None:
                clearml_logger.report_scalar(title, name, value=row[name], iteration=row["after_step"])
    if import_tensorboard and "tensorboard" not in reported:
        reported.add("tensorboard")
        for tag, values in scalars.items():
            title, _, series = tag.partition("/")
            for step, value, _ in values:
                clearml_logger.report_scalar(title, series or title, value=value, iteration=step)
    clearml_logger.flush()
    task.flush(wait_for_uploads=True)
    state_path.write_text(json.dumps(sorted(reported)))
    if status in {"completed", "created"}:
        task.mark_completed(force=True)
    elif status != "in_progress":
        task.mark_stopped(force=True)
    return task.get_output_log_web_page()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--pool-target", type=int, default=256, help="phones a full train rollout uses (batch x n)")
    parser.add_argument("--clearml", metavar="PROJECT", default=None, help="also report to this ClearML project")
    parser.add_argument("--clearml-import-tensorboard", action="store_true")
    parser.add_argument("--final", action="store_true", help="the run has ended: also report the latest eval round")
    args = parser.parse_args()
    run_dir: Path = args.run_dir

    scalars = read_tensorboard(run_dir)
    step_events = scalars.get("perf/step_time", [])
    ends = [wall for _, _, wall in step_events]
    labels = [step for step, _, _ in step_events]
    by_step = {tag: {step: value for step, value, _ in values} for tag, values in scalars.items()}

    rollouts = [row for path in (run_dir / "rollouts").glob("*.json")
                if (row := read_rollout_row(path)) is not None]
    groups = read_jsonl(run_dir / "groups.jsonl")
    system = read_jsonl(run_dir / "metrics" / "system.jsonl")

    steps: dict[int, dict[str, Any]] = {}

    def slot(index: int) -> dict[str, Any]:
        return steps.setdefault(index, {"sessions": [], "groups": [], "system": []})

    for row in rollouts:
        if row.get("mode", "train") == "train" and row.get("finished_at"):
            slot(window_index(ends, timestamp(row["finished_at"])))["sessions"].append(row)
    for row in groups:
        if row.get("mode", "train") == "train":
            slot(window_index(ends, timestamp(row["ts"])))["groups"].append(row)
    for row in system:
        slot(window_index(ends, row["ts"]))["system"].append(row)

    out_rows = []
    for index in sorted(steps):
        data = steps[index]
        if not data["sessions"] and not data["groups"]:
            continue  # eval / checkpoint time after the last step: no train sessions to report
        step = labels[index] if index < len(labels) else (labels[-1] + 1 if labels else 0)
        sessions = data["sessions"]
        scored = [row["reward"] for row in sessions if row.get("env_error") is None and row.get("reward") is not None]
        train_groups = data["groups"]
        samples = data["system"]
        gpu = [statistics.fmean(sample["gpu_util"]) for sample in samples if sample.get("gpu_util")]
        alive = [sample["pool_alive"] for sample in samples if "pool_alive" in sample]
        busy = [sample["pool_busy"] for sample in samples if "pool_busy" in sample]
        out_rows.append(
            {
                "step": step,
                "in_progress": index >= len(labels),
                "groups": len(train_groups),
                "effective_group_ratio": mean([float(bool(row["valid"])) for row in train_groups]),
                "sessions": len(sessions),
                "env_errors": sum(row.get("env_error") is not None for row in sessions),
                "train_pass_rate": mean(scored),
                "mean_agent_steps": mean([row["steps"] for row in sessions]),
                "step_wall_s": by_step.get("perf/step_time", {}).get(step),
                "rollout_s": by_step.get("perf/rollout_time", {}).get(step),
                "train_s": by_step.get("perf/train_time", {}).get(step),
                "gpu_util_mean": mean(gpu),
                "cpu_util_mean": mean([sample["cpu_util"] for sample in samples]),
                "mem_gb_max": max((sample["mem_gb"] for sample in samples if sample.get("mem_gb") is not None), default=None),
                "pool_alive_mean": mean(alive),
                "pool_alive_max": max(alive) if alive else None,
                "pool_busy_mean": mean(busy),
                "pool_util": mean([value / args.pool_target for value in alive]),
            }
        )

    # Eval rounds come from Relax's group_id "eval:<dataset>:<rollout_id>:prepare_group_<k>": rollout_id is
    # the 0-based train step just completed, except the pre-train round, which is also 0. A round with id 0
    # is the pre-train one when its sessions started before the first train step ended. Steps finish in
    # the tensorboard only after their eval and checkpoint, so time windows alone cannot place a round.
    first_step_end = ends[0] if ends else float("inf")
    rounds: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rollouts:
        if row.get("mode") == "eval" and row.get("finished_at"):
            parts = str(row.get("group_id") or "").split(":")
            started = timestamp(row["finished_at"]) - float(row.get("wallclock_s") or 0)
            if len(parts) >= 3 and parts[0] == "eval" and parts[2].isdigit():
                rollout_id = int(parts[2])
                after_step = 0 if rollout_id == 0 and started < first_step_end else rollout_id + 1
                dataset = parts[1]
            else:
                dataset, after_step = "?", window_index(ends, started)
            rounds.setdefault((dataset, after_step), []).append(row)
    eval_rows = []
    official_scores = {
        (record["dataset"], record["completed_updates"]): record["metrics"]
        for record in read_jsonl(run_dir / "metrics" / "heldout-eval.jsonl")
    }
    for (dataset, after_step), rows in sorted(rounds.items(), key=lambda entry: entry[0][1]):
        scored = [row["reward"] for row in rows if row.get("env_error") is None and row.get("reward") is not None]
        finishes = [timestamp(row["finished_at"]) for row in rows]
        started = min(finish - float(row.get("wallclock_s") or 0) for finish, row in zip(finishes, rows))
        scores = official_scores.get((dataset, after_step), {})
        astra_key = f"eval/{dataset}/astra_heldout_acc"
        eval_rows.append(
            {
                "dataset": dataset,
                "after_step": after_step,
                "sessions": len(rows),
                "tasks": len({row["task_id"] for row in rows}),
                "env_errors": len(rows) - len(scored),
                "heldout_pass_rate": scores.get(f"eval/{dataset}/heldout_acc", mean(scored)),
                **({"heldout_pass_rate_astra": scores[astra_key]} if astra_key in scores else {}),
                "passed": int(sum(scored)),
                "wall_s": round(max(finishes) - started, 1),
            }
        )
    relax_eval = {tag: [(step, round(value, 4)) for step, value, _ in values] for tag, values in scalars.items() if tag.startswith("eval/")}

    metrics_dir = run_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in out_rows), encoding="utf-8")
    (metrics_dir / "eval.jsonl").write_text("".join(json.dumps(row) + "\n" for row in eval_rows), encoding="utf-8")

    def cell(value: Any) -> str:
        return "-" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))

    columns = ["step", "groups", "effective_group_ratio", "sessions", "env_errors", "train_pass_rate", "mean_agent_steps",
               "step_wall_s", "rollout_s", "gpu_util_mean", "cpu_util_mean", "mem_gb_max", "pool_alive_mean", "pool_util"]
    lines = [f"# {run_dir.name} 训练记录", "", f"生成：`relax_plugin/tools/run_metrics.py`，{time.strftime('%Y-%m-%d %H:%M:%S')}。", "",
             "## 每步", "", "| " + " | ".join(columns) + " |", "|" + "---:|" * len(columns)]
    for row in out_rows:
        lines.append("| " + " | ".join(cell(row[name]) + ("*" if name == "step" and row["in_progress"] else "") for name in columns) + " |")
    eval_columns = ["dataset", "after_step", "sessions", "env_errors", "passed", "heldout_pass_rate"]
    if any("heldout_pass_rate_astra" in row for row in eval_rows):
        eval_columns.append("heldout_pass_rate_astra")
    eval_columns.append("wall_s")
    lines += ["", "`*` = 进行中。", "", "## 评测", "",
              "| " + " | ".join(eval_columns) + " |", "|---|" + "---:|" * (len(eval_columns) - 1)]
    for row in eval_rows:
        lines.append("| " + " | ".join(cell(row.get(name)) for name in eval_columns) + " |")
    if relax_eval:
        lines += ["", "Relax 自带 eval 标量：", "", "```", json.dumps(relax_eval, ensure_ascii=False), "```"]
    (metrics_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if args.clearml:
        print("clearml:", report_clearml(args.clearml, run_dir, out_rows, eval_rows, scalars, args.clearml_import_tensorboard, args.final))


if __name__ == "__main__":
    main()
