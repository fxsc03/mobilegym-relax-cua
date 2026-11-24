"""Prepare, start and inspect a fixed-split MobileGym GRPO run."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


PROJECT = Path(os.environ["MOBILEGYM_PROJECT_ROOT"])
PLUGIN = PROJECT / "relax_plugin"
RUNS = Path(os.environ["RUNS_DIR"]).resolve()
CKPTS = Path(os.environ["CKPT_ROOT"]).resolve()
sys.path.insert(0, str(PLUGIN / "data"))
from make_task_parquet import read_task_ids


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def run_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise argparse.ArgumentTypeError("Use 1–64 letters, digits, dots, dashes or underscores")
    return value


def write_parquet(task_ids, registry, output, tool, *extra):
    subprocess.run([
        sys.executable, str(PLUGIN / "data/make_task_parquet.py"),
        "--task-ids", str(task_ids), "--registry", str(registry), "--output", str(output),
        "--tool-config", tool, *extra,
    ], check=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(args, run_dir):
    if run_dir.exists() or (CKPTS / args.run).exists():
        raise ValueError(f"Choose an unused run name; found {run_dir} or {CKPTS / args.run}")
    if args.max_steps < 0 or args.samples < 2:
        raise ValueError("GRPO requires at least two samples per task and a nonnegative environment step cap")
    train_ids = read_task_ids(args.train_ids)
    if not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("The training split must contain distinct task IDs")
    eval_ids = [] if args.no_eval else read_task_ids(args.heldout_ids)
    if not args.no_eval:
        if not eval_ids or len(eval_ids) != len(set(eval_ids)):
            raise ValueError("The held-out split must contain distinct task IDs")
        if set(train_ids).intersection(eval_ids):
            raise ValueError("Training and held-out task IDs overlap")
    RUNS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNS) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        write_json(staging / "train-ids.json", {"task_ids": train_ids})
        write_parquet(staging / "train-ids.json", args.registry, staging / "train.parquet", args.tool_config,
                      "--num-rows", str(args.steps * args.groups), "--seed", str(args.seed))
        if eval_ids:
            write_json(staging / "task_ids.json", {"task_ids": eval_ids})
            write_parquet(staging / "task_ids.json", args.registry, staging / "heldout.parquet", args.tool_config)
            write_json(staging / "eval-config.json", {
                "eval": {
                    "defaults": {
                        "input_key": "prompt", "label_key": "label", "metadata_key": "extra_info",
                        "n_samples_per_eval_prompt": 5, "temperature": 1.0, "top_p": 1.0, "top_k": -1,
                        "max_response_len": 4096,
                    },
                    "datasets": [{
                        "name": "mobilegym_heldout", "path": str(run_dir / "heldout.parquet"),
                        "metadata_overrides": {"evaluation_only": True},
                    }],
                },
            })
        write_json(staging / "launch-config.json", {
            "steps": args.steps, "groups": args.groups, "samples": args.samples, "seed": args.seed,
            "max_steps": args.max_steps, "tool_config": args.tool_config, "eval_interval": args.eval_interval,
            "save_interval": args.save_interval, "save_checkpoints": not args.no_checkpoints,
        })
        staging.rename(run_dir)
    print(f"Prepared {args.run}: {args.steps} updates × {args.groups} tasks × {args.samples} episodes")
    print(f"Dataset: {len(train_ids)} training tasks; {len(eval_ids)} held-out tasks")
    print(run_dir)


def launch(run, run_dir):
    config = json.loads((run_dir / "launch-config.json").read_text())
    env = {
        **os.environ, "RUN_ID": run, "RUN_DIR": str(run_dir), "CKPT_DIR": str(CKPTS / run),
        "NUM_ROLLOUT": str(config["steps"]), "ROLLOUT_BATCH": str(config["groups"]),
        "N_SAMPLES": str(config["samples"]), "SEED": str(config["seed"]),
        "MAX_STEPS": str(config["max_steps"]), "SAVE_INTERVAL": str(config["save_interval"]),
        "SAVE_CHECKPOINTS": str(int(config["save_checkpoints"])),
        "MOBILEGYM_EVAL_CONFIG": str(run_dir / "eval-config.json") if (run_dir / "eval-config.json").exists() else "",
        "MOBILEGYM_EVAL_INTERVAL": str(config["eval_interval"]),
    }
    script = PLUGIN / "scripts/train-grpo.sh"
    os.execvpe("bash", ["bash", str(script)], env)


def status(run, run_dir):
    if not (run_dir / "launch-config.json").exists():
        raise ValueError(f"Unknown run {run}; expected {run_dir}")
    print(f"Run directory: {run_dir}")
    job = run_dir / "ray_job_id"
    if job.is_file():
        api = (run_dir / "ray_address").read_text().strip()
        job_id = job.read_text().strip()
        try:
            opener = build_opener(ProxyHandler({}))
            with opener.open(f"{api}/api/jobs/{job_id}", timeout=5) as response:
                result = json.load(response)
            print(f"Ray job {job_id}: {result['status']}")
        except (URLError, KeyError, ValueError):
            print(f"Ray job {job_id}: unavailable at {api}")
    else:
        print("Prepared")
    latest = CKPTS / run / "megatron/latest_checkpointed_iteration.txt"
    if latest.is_file():
        print(f"Checkpoint {latest.read_text().strip()} under {latest.parent}")
    evaluations = run_dir / "metrics/heldout-eval.jsonl"
    if evaluations.is_file():
        for line in evaluations.read_text().splitlines():
            record = json.loads(line)
            accuracy = record["metrics"][f"eval/{record['dataset']}/heldout_acc"]
            print(f"heldout_acc at step {record['completed_updates']}: {accuracy:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("run", type=run_name)
    plan.add_argument("--steps", type=positive, default=50)
    plan.add_argument("--groups", type=positive, default=8)
    plan.add_argument("--samples", type=positive, default=8)
    plan.add_argument("--seed", type=int, default=20261022)
    plan.add_argument("--max-steps", type=int, default=0, help="environment action cap; 0 uses each task's budget")
    plan.add_argument("--train-ids", type=Path, default=PROJECT / "configs/train512.json")
    plan.add_argument("--heldout-ids", type=Path, default=PROJECT / "configs/heldout10.json")
    plan.add_argument("--registry", type=Path, default=PROJECT / "taskdb_v1/registry_train.jsonl")
    plan.add_argument("--tool-config", choices=("hybrid", "gui_only"), default="hybrid")
    plan.add_argument("--eval-interval", type=positive, default=10)
    plan.add_argument("--save-interval", type=positive, default=10)
    plan.add_argument("--no-eval", action="store_true")
    plan.add_argument("--no-checkpoints", action="store_true")
    commands.add_parser("train").add_argument("run", type=run_name)
    commands.add_parser("status").add_argument("run", type=run_name)
    args = parser.parse_args()
    try:
        run_dir = RUNS / args.run
        if args.command == "prepare":
            prepare(args, run_dir)
        elif args.command == "train":
            launch(args.run, run_dir)
        else:
            status(args.run, run_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
