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
MOBILEGYM_TEST_IDS = PROJECT / "MobileGym-plusplus/bench_env/splits/test.txt"
OM2_SPLITS = PROJECT / "configs/om2rl-holdout128"
TRAIN2347 = OM2_SPLITS / "train2347.json"
HOLDOUT128 = OM2_SPLITS / "holdout128.json"
sys.path.insert(0, str(PLUGIN / "data"))
sys.path.insert(0, str(PLUGIN))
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
    registry_args = ["--registry", str(registry)] if registry is not None else []
    subprocess.run([
        sys.executable, str(PLUGIN / "data/make_task_parquet.py"),
        "--task-ids", str(task_ids), *registry_args, "--output", str(output),
        "--tool-config", tool, *extra,
    ], check=True)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(args, run_dir):
    if (args.grounded_verifier_repair or args.direct_verifier_repair
            or args.native_verifier_repair or args.structured_verifier_repair
            or args.structured_local_verifier_repair):
        args.group_verifier_repair = True
    if args.turn_credit and args.milestone_credit:
        raise ValueError("Choose either --turn-credit or --milestone-credit")
    if args.milestone_credit and args.eval_only:
        raise ValueError("--milestone-credit is only used during training")
    if args.turn_credit and (args.eval_only or not (
        args.grounded_verifier_repair or args.direct_verifier_repair or args.native_verifier_repair
        or args.structured_verifier_repair or args.structured_local_verifier_repair
    )):
        raise ValueError("--turn-credit requires the frozen grounded verifier worker during training")
    if run_dir.exists() or (CKPTS / args.run).exists():
        raise ValueError(f"Choose an unused run name; found {run_dir} or {CKPTS / args.run}")
    resume = {}
    if args.resume_from:
        source = args.resume_from.resolve()
        iteration = int((source / "latest_checkpointed_iteration.txt").read_text().strip())
        if args.eval_only or not 0 <= iteration < args.steps - 1:
            raise ValueError("The target must exceed the completed training updates")
        if not (source / f"iter_{iteration:07d}/.metadata").is_file() or not (
            source / f"dataset/global_dataset_state_dict_{iteration}.pt"
        ).is_file():
            raise ValueError(f"Incomplete model or sampler checkpoint under {source}")
        resume = {"resume_from": str(source), "resume_iteration": iteration}
    if args.continue_clearml_task and not resume:
        raise ValueError("Continuing a ClearML task requires a training checkpoint")
    if args.max_steps < 0 or args.samples < 2:
        raise ValueError("GRPO requires at least two samples per task and a nonnegative environment step cap")
    if args.passrate_ema and (args.eval_only or args.verifier_goal_audit or args.verifier_repair):
        raise ValueError("M1 uses training rollouts and the original verifier")
    if args.group_verifier_repair and (not args.passrate_ema or args.samples != 8):
        raise ValueError("Group verifier repair requires --passrate-ema and 8 samples per task")
    if args.candidate_groups is not None and (not args.passrate_ema or args.candidate_groups < args.groups):
        raise ValueError("Candidate concurrency requires EMA sampling and at least as many candidates as training groups")
    if args.repair_gpu is not None and (args.repair_gpu < 0 or not args.structured_local_verifier_repair):
        raise ValueError("--repair-gpu needs a nonnegative local GPU index and structured-local verifier repair")
    if args.save_at_eval and (args.no_eval or args.eval_only or args.no_checkpoints):
        raise ValueError("--save-at-eval requires both training checkpoints and evaluation")
    if args.eval_only and (args.no_eval or args.eval_before_train is False or args.verifier_repair or args.verifier_goal_audit):
        raise ValueError("Evaluation-only runs require initial evaluation and have no training verifier repair")
    train_ids = [] if args.eval_only else read_task_ids(args.train_ids)
    if not args.eval_only and (not train_ids or len(train_ids) != len(set(train_ids))):
        raise ValueError("The training split must contain distinct task IDs")
    train2347 = args.train_ids.resolve() == TRAIN2347.resolve()
    if train2347 and args.heldout_ids is None and not (args.paired_eval or args.bench215):
        args.heldout_ids = HOLDOUT128
    holdout128 = args.heldout_ids is not None and args.heldout_ids.resolve() == HOLDOUT128.resolve()
    if args.eval_interval is None:
        args.eval_interval = 25 if holdout128 else 10
    if train2347 and args.task_max_steps is None and args.max_steps == 0:
        args.task_max_steps = 55
    official_eval = args.heldout_ids is None
    bench_tasks = []
    if args.bench215:
        if not (args.eval_only and args.paired_eval and official_eval):
            raise ValueError("--bench215 requires --eval-only --paired-eval and its own published split")
        manifest = json.loads((PROJECT / "MobileGym-plusplus/bench215/official.json").read_text())
        bench_tasks = manifest["tasks"]
        if len(bench_tasks) != 215:
            raise ValueError("Bench215 requires 215 published tasks")
    if args.paired_eval and (args.no_eval or not official_eval):
        raise ValueError("--paired-eval requires the official test split and evaluation enabled")
    if args.bench215:
        eval_ids = [row["task_id"] for row in bench_tasks]
    else:
        eval_ids = [] if args.no_eval else read_task_ids(args.heldout_ids or MOBILEGYM_TEST_IDS)
    eval_samples = 1 if official_eval or holdout128 else 5
    initial_eval_default = not (official_eval or holdout128)
    eval_before_train = args.eval_only or (args.eval_before_train if args.eval_before_train is not None else initial_eval_default)
    if not args.no_eval:
        if not eval_ids or len(eval_ids) != len(set(eval_ids)):
            raise ValueError("The held-out split must contain distinct task IDs")
        if official_eval and not args.bench215 and len(eval_ids) != 256:
            raise ValueError("The official MobileGym test split must contain 256 tasks")
        if set(train_ids).intersection(eval_ids):
            raise ValueError("Training and held-out task IDs overlap")
    RUNS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUNS) as temp:
        staging = Path(temp) / "run"
        staging.mkdir()
        if train_ids:
            write_json(staging / "train-ids.json", {"task_ids": train_ids})
            order = () if args.passrate_ema else ("--num-rows", str(args.steps * args.groups), "--seed", str(args.seed))
            write_parquet(staging / "train-ids.json", args.registry, staging / "train.parquet", args.tool_config, *order)
        if eval_ids:
            write_json(staging / "task_ids.json", {"task_ids": eval_ids})
            if holdout128 and args.heldout_astra_verifiers:
                from mobilegym_agent.heldout_astra import install_bundle
                install_bundle(args.heldout_astra_verifiers, staging, eval_ids)
            modes = ("gui_only", "hybrid") if args.paired_eval else ("gui_only" if official_eval else args.tool_config,)
            datasets = []
            for mode in modes:
                filename = f"heldout-{mode}.parquet" if args.paired_eval else "heldout.parquet"
                name = "mobilegym_test256" if official_eval else "mobilegym_heldout"
                if holdout128:
                    name = "heldout128"
                if args.bench215:
                    import pyarrow as pa
                    import pyarrow.parquet as pq
                    name = "mobilegympp_bench215"
                    rows = [{"prompt": [{"role": "user", "content": t["instruction"]}], "label": "",
                             "extra_info": {"task_id": t["task_id"], "tool_config": mode}} for t in bench_tasks]
                    pq.write_table(pa.Table.from_pylist(rows), staging / filename)
                else:
                    write_parquet(staging / "task_ids.json", None if official_eval else args.registry,
                                  staging / filename, mode, *(["--official-mobilegym"] if official_eval else []))
                datasets.append({
                    "name": f"{name}_{mode}" if args.paired_eval else name,
                    "path": str(run_dir / filename),
                    "metadata_overrides": {"evaluation_only": True, "official_mobilegym": official_eval and not args.bench215},
                })
            write_json(staging / "eval-config.json", {
                "eval": {
                    "defaults": {
                        "input_key": "prompt", "label_key": "label", "metadata_key": "extra_info",
                        "n_samples_per_eval_prompt": eval_samples, "temperature": 0.0 if args.bench215 else 1.0,
                        "top_p": 1.0, "top_k": -1,
                        "max_response_len": 4096,
                    },
                    "datasets": datasets,
                },
            })
        write_json(staging / "launch-config.json", {
            **resume,
            **({"continue_clearml_task": args.continue_clearml_task} if args.continue_clearml_task else {}),
            "bench215": args.bench215,
            "steps": 0 if args.eval_only else args.steps, "groups": args.groups, "samples": args.samples, "seed": args.seed,
            "balance_data": args.balance_data and not args.eval_only,
            **({"candidate_groups": args.candidate_groups} if args.candidate_groups is not None else {}),
            **({"repair_gpu": args.repair_gpu} if args.repair_gpu is not None else {}),
            **({"keep_eval_checkpoints": True} if args.save_at_eval else {}),
            "passrate_ema": args.passrate_ema,
            **({"grounded_verifier_repair": True} if args.grounded_verifier_repair else {}),
            **({"direct_verifier_repair": True} if args.direct_verifier_repair else {}),
            **({"native_verifier_repair": True} if args.native_verifier_repair else {}),
            **({"structured_verifier_repair": True} if args.structured_verifier_repair else {}),
            **({"structured_local_verifier_repair": True} if args.structured_local_verifier_repair else {}),
            **({"turn_credit": True} if args.turn_credit else {}),
            **({"milestone_credit": True} if args.milestone_credit else {}),
            "max_steps": args.max_steps, "task_max_steps": args.task_max_steps, "tool_config": args.tool_config, "eval_interval": args.eval_interval,
            "eval_samples": eval_samples, "eval_before_train": eval_before_train,
            "verifier_repair": args.verifier_repair or args.verifier_goal_audit or args.group_verifier_repair,
            "verifier_goal_audit": args.verifier_goal_audit or args.group_verifier_repair,
            "group_verifier_repair": args.group_verifier_repair,
            "save_interval": args.eval_interval if args.save_at_eval else args.save_interval,
            "save_checkpoints": not (args.eval_only or args.no_checkpoints),
        })
        staging.rename(run_dir)
    if args.eval_only:
        print(f"Prepared initial-model evaluation {args.run}")
    else:
        print(f"Prepared {args.run}: {args.steps} updates × {args.groups} tasks × {args.samples} episodes")
    print(f"Dataset: {len(train_ids)} training tasks; {len(eval_ids)} held-out tasks")
    print(run_dir)


def launch(run, run_dir):
    config = json.loads((run_dir / "launch-config.json").read_text())
    source = config.get("resume_from", "")
    if source and (Path(source) / "latest_checkpointed_iteration.txt").read_text().strip() != str(config["resume_iteration"]):
        raise ValueError("Resume checkpoint changed since preparation")
    env = {
        **os.environ, "RUN_ID": run, "RUN_DIR": str(run_dir), "CKPT_DIR": str(CKPTS / run),
        "MOBILEGYM_RESUME_FROM": source, "RELAX_CLEARML_RESUME_TASK_ID": config.get("continue_clearml_task", ""),
        "NUM_ROLLOUT": str(config["steps"]), "ROLLOUT_BATCH": str(config["groups"]),
        "CANDIDATE_GROUPS": str(config.get("candidate_groups", config["groups"])),
        "MOBILEGYM_REPAIR_GPU": str(config.get("repair_gpu", "")),
        "KEEP_EVAL_CHECKPOINTS": str(int(config.get("keep_eval_checkpoints", False))),
        "N_SAMPLES": str(config["samples"]), "SEED": str(config["seed"]),
        "TRAIN_BALANCE_DATA": str(int(config.get("balance_data", False))),
        "MOBILEGYM_PASSRATE_EMA": str(int(config.get("passrate_ema", False))),
        "TASK_MAX_STEPS": str(config.get("task_max_steps") or 0),
        "MAX_STEPS": str(config["max_steps"]), "SAVE_INTERVAL": str(config["save_interval"]),
        "SAVE_CHECKPOINTS": str(int(config["save_checkpoints"])),
        "MOBILEGYM_EVAL_CONFIG": str(run_dir / "eval-config.json") if (run_dir / "eval-config.json").exists() else "",
        "MOBILEGYM_EVAL_INTERVAL": str(config["eval_interval"]),
        "MOBILEGYM_BENCH215": str(int(config.get("bench215", False))),
        "MOBILEGYM_REPAIR": str(int(config.get("verifier_repair", False))),
        "MOBILEGYM_GOAL_AUDIT": str(int(config.get("verifier_goal_audit", False))),
        "MOBILEGYM_GROUP_REPAIR": str(int(config.get("group_verifier_repair", False))),
        "MOBILEGYM_TURN_CREDIT": str(int(config.get("turn_credit", False))),
        "MOBILEGYM_MILESTONE_CREDIT": str(int(config.get("milestone_credit", False))),
        "MOBILEGYM_GROUNDED_REPAIR": (
            "structured-local" if config.get("structured_local_verifier_repair")
            else "structured" if config.get("structured_verifier_repair")
            else "native" if config.get("native_verifier_repair")
            else "direct" if config.get("direct_verifier_repair")
            else str(int(config.get("grounded_verifier_repair", False)))
        ),
        "MOBILEGYM_EVAL_SAMPLES": str(config.get("eval_samples", 5)),
        "MOBILEGYM_EVAL_BEFORE_TRAIN": str(int(config.get("eval_before_train", True))),
    }
    script = PLUGIN / "scripts/train-grpo.sh"
    # A launcher may follow Ray logs for days. Keep its shell program stable
    # if the shared checkout changes while the job is running.
    os.execvpe("bash", ["bash", "-c", script.read_text(), str(script)], env)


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
            message = f"{record['dataset']} heldout_acc at step {record['completed_updates']}: {accuracy:.1%}"
            if "astra" in record:
                dual = record["astra"]
                message += (f", Astra {dual['astra_pass_rate_with_fallback']:.1%}"
                            if "astra_pass_rate_with_fallback" in dual else ", Astra scoring incomplete")
            print(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("prepare")
    plan.add_argument("run", type=run_name)
    plan.add_argument("--steps", type=positive, default=50)
    plan.add_argument("--resume-from", type=Path, help="load a saved Megatron model, optimizer and sampler; steps is the total target")
    plan.add_argument("--continue-clearml-task", help="append absolute training steps to this ClearML task ID")
    plan.add_argument("--groups", type=positive, default=8)
    plan.add_argument("--candidate-groups", type=positive, help="concurrent candidate groups before DAPO filtering")
    plan.add_argument("--repair-gpu", type=int, help="local GPU index shared with a synchronous training run")
    plan.add_argument("--turn-credit", action="store_true", help="apply frozen 9B turn-level credit during training")
    plan.add_argument("--milestone-credit", action="store_true",
                      help="apply group repaired-success milestone segment shielding and zero-diff loop pruning")
    plan.add_argument("--save-at-eval", action="store_true", help="keep each evaluation checkpoint and the final checkpoint")
    plan.add_argument("--samples", type=positive, default=8)
    plan.add_argument("--passrate-ema", action="store_true", help="sample the complete training pool by EMA and filter zero-advantage groups")
    plan.add_argument("--balance-data", action=argparse.BooleanOptionalAction,
                      default=os.environ.get("TRAIN_BALANCE_DATA") == "1",
                      help="balance training rows by token length across data-parallel ranks")
    plan.add_argument("--seed", type=int, default=20261022)
    plan.add_argument("--max-steps", type=int, default=0, help="environment action cap; 0 uses each task's budget")
    plan.add_argument("--task-max-steps", type=positive, help="override the action budget for every training episode")
    plan.add_argument("--train-ids", type=Path,
                      default=Path(os.environ.get("MOBILEGYM_TRAIN_IDS") or TRAIN2347))
    plan.add_argument("--heldout-ids", type=Path, help="custom held-out split; train2347 uses holdout128")
    plan.add_argument("--heldout-astra-verifiers", type=Path, default=os.environ.get("MOBILEGYM_HELDOUT_ASTRA_VERIFIERS"),
                      help="approved verifiers.jsonl to replay on the same holdout128 episodes")
    plan.add_argument("--registry", type=Path,
                      default=Path(os.environ.get("MOBILEGYM_TRAIN_REGISTRY") or PROJECT / "taskdb_v1/registry_train.jsonl"))
    plan.add_argument("--tool-config", choices=("hybrid", "gui_only"), default="hybrid")
    plan.add_argument("--eval-interval", type=positive, help="completed updates between evals (25 for holdout128, otherwise 10)")
    plan.add_argument("--paired-eval", action="store_true",
                      help="evaluate the same 256 official tasks in gui_only and hybrid separately")
    plan.add_argument("--eval-only", action="store_true", help="evaluate the original Hugging Face model with zero training updates")
    plan.add_argument("--bench215", action="store_true", help="use the published MobileGym++ Bench215 evaluator and split")
    plan.add_argument("--eval-before-train", action=argparse.BooleanOptionalAction, default=None,
                      help="also evaluate the starting model; off by default for the official split")
    plan.add_argument("--save-interval", type=positive, default=os.environ.get("MOBILEGYM_SAVE_INTERVAL", "10"))
    plan.add_argument("--no-eval", action="store_true")
    plan.add_argument("--no-checkpoints", action="store_true")
    plan.add_argument("--verifier-repair", action="store_true",
                      help="use the frozen starting model to propose mutation-tested training verifier patches")
    plan.add_argument("--verifier-goal-audit", action="store_true",
                      help="compare the task, current verifier and per-episode state changes, including unanimous groups")
    plan.add_argument("--group-verifier-repair", action="store_true",
                      help="audit complete groups with the frozen base before DAPO filtering and EMA updates")
    grounded = plan.add_mutually_exclusive_group()
    grounded.add_argument("--grounded-verifier-repair", action="store_true",
                          help="generate evidence-bound training verifiers and gate same-task reuse on real correct controls")
    grounded.add_argument("--direct-verifier-repair", action="store_true",
                          help="ask the frozen model once per eligible group for a verifier patch and replay it on real evidence")
    grounded.add_argument("--native-verifier-repair", action="store_true",
                          help="ask the frozen model for native JSON checks and replay the original verifier")
    grounded.add_argument("--structured-verifier-repair", action="store_true",
                          help="compile evidence from the frozen model into supported verifier checks")
    grounded.add_argument("--structured-local-verifier-repair", action="store_true",
                          help="apply structured field and count checks only to the group that supplied the evidence")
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
