"""Task ids -> Relax prompt parquet (metadata-only tasks; the agent builds its own messages).

    python3 make_task_parquet.py --task-ids configs/b5_tasks.txt --output smoke.parquet [--limit 1]
    python3 make_task_parquet.py --task-ids $S/configs/train512.json --registry $S/taskdb_v1/registry_train.jsonl \
        --output train.parquet --num-rows 4800 --seed 20261022

``--task-ids`` is a text file (one id per line) or a split file from taskdb/sample_splits.py
(``{"task_ids": [...]}``). ``om2rl.*`` ids are looked up in ``--registry``; other ids come from
bench_env's TaskRegistry.

``--num-rows N`` writes N rows built from consecutive seeded permutations of the task list
(epoch e = permutation e), so every task is drawn equally often and the order is fixed by the
seed. Relax then reads the file in order (no --rollout-shuffle); a file longer than
num_rollout x rollout_batch_size also keeps Relax's per-epoch eval trigger from firing.

Columns: ``prompt`` (one user message with the instruction; Relax needs an input column),
``label`` (empty; reward comes from the env verifier), ``extra_info`` (-> sample.metadata:
task_id, tool_config, instruction, apps, max_steps).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def read_task_ids(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return list(json.loads(text)["task_ids"])
    return [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def task_rows(task_ids: list[str], registry_path: Path | None, tool_config: str, *,
              official_mobilegym: bool = False) -> list[dict]:
    registry = {}
    if registry_path is not None:
        for line in registry_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["tool_config"] == tool_config:
                    registry[row["task_id"]] = row
    bench_registry = None
    if official_mobilegym:
        from bench_env.config import RunnerConfig

        benchmark = RunnerConfig(agent="qwen35_session", model_name="")
    rows = []
    for task_id in task_ids:
        if task_id in registry:
            entry = registry[task_id]
            instruction, apps, max_steps = entry["instruction"], list(entry["apps"]), int(entry["max_steps"])
        elif task_id.startswith("om2rl."):
            raise SystemExit(f"{task_id} not in --registry")
        else:
            if bench_registry is None:
                from bench_env.task.registry import TaskRegistry

                bench_registry = TaskRegistry()
            task = bench_registry.create_task(task_id)
            # Official instructions can depend on the phone state sampled by setup().
            # The MobileGym agent reads the rendered instruction from that session.
            instruction = task.templates[0] if official_mobilegym else task.description
            apps = list(task.apps)
            max_steps = benchmark.get_max_steps(task) if official_mobilegym else int(task.max_steps or 45)
        rows.append(
            {
                "prompt": [{"role": "user", "content": instruction}],
                "label": "",
                "extra_info": {
                    "task_id": task_id,
                    "tool_config": tool_config,
                    "instruction": instruction,
                    "apps": json.dumps(apps, ensure_ascii=False),
                    "max_steps": max_steps,
                },
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-ids", required=True, type=Path, help="id-per-line text file or split .json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--registry", type=Path, default=None, help="taskdb registry jsonl (needed for om2rl.* ids)")
    parser.add_argument("--tool-config", default="hybrid", choices=["hybrid", "gui_only"])
    parser.add_argument("--official-mobilegym", action="store_true", help="use official per-task eval budgets")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-rows", type=int, default=None, help="repeat seeded permutations up to this many rows")
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()

    rows = task_rows(read_task_ids(args.task_ids)[: args.limit], args.registry, args.tool_config,
                     official_mobilegym=args.official_mobilegym)
    if not rows or (args.num_rows is not None and args.num_rows < 1):
        parser.error("The task split and row count must be nonempty")
    if args.num_rows is not None:
        rng = random.Random(args.seed)
        ordered: list[dict] = []
        while len(ordered) < args.num_rows:
            epoch = list(rows)
            rng.shuffle(epoch)
            ordered.extend(epoch)
        rows = ordered[: args.num_rows]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.output, index=False)
    print(f"wrote {len(rows)} rows ({len({row['extra_info']['task_id'] for row in rows})} tasks) -> {args.output}")


if __name__ == "__main__":
    main()
