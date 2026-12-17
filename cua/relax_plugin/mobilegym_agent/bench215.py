"""Run the published Bench215 eval against the initial model served by Relax."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import urlsplit
from urllib.request import build_opener, ProxyHandler


def run_on_phone_host(run_dir, model_url):
    run = Path(run_dir)
    repo = Path(os.environ["MOBILEGYM_REPO"])
    manifest = json.loads((repo / "bench215/official.json").read_text())
    instructions = {row["task_id"]: row["instruction"] for row in manifest["tasks"]}
    published = json.loads((repo / "bench_env/benchmark/official.json").read_text())
    if len(instructions) != 215 or published["tasks"] != manifest["tasks"]:
        raise ValueError("Bench215 entry point and published task list disagree")
    env = dict(os.environ)
    env["PY"] = env["MOBILEGYM_AGENT_PYTHON"]
    fontconfig = Path(env["PLAYWRIGHT_BROWSERS_PATH"]).parent / "phone-fonts/fonts.conf"
    if not fontconfig.is_file():
        raise FileNotFoundError(fontconfig)
    env["FONTCONFIG_FILE"] = str(fontconfig)
    env["NO_PROXY"] = ",".join((urlsplit(model_url).hostname, "localhost", "127.0.0.1", env.get("NO_PROXY", "")))
    env["no_proxy"] = env["NO_PROXY"]
    with build_opener(ProxyHandler({})).open(model_url + "/models", timeout=30) as response:
        models = [item["id"] for item in json.load(response)["data"]]
    if "Qwen3.5-9B" not in models:
        raise ValueError(f"Expected the original Qwen3.5-9B endpoint, found {models}")
    output = run / "bench215"
    output.mkdir(exist_ok=True)
    (output / "inference.json").write_text(json.dumps({"model_url": model_url, "models": models,
        "manifest_sha256": hashlib.sha256((repo / "bench215/official.json").read_bytes()).hexdigest(),
        "protocol": manifest["protocol"], "temperature": 0, "parallel_per_mode": 24}, indent=2))

    def evaluate(mode):
        dest = output / mode
        command = ["zsh", str(repo / "bench_env/benchmark/run.sh"), "--mode", mode,
                   "--env-url", env["MOBILEGYM_ENV_URL"], "--model-base-url", model_url,
                   "--model-api-key", "EMPTY", "--model-name", "Qwen3.5-9B", "--parallel", "24",
                   "--output-dir", str(dest)]
        with (output / f"{mode}.log").open("w") as log:
            proc = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode not in (0, 2) or not (dest / "summary.json").is_file():
            raise RuntimeError(f"{mode} CLI exited {proc.returncode}; read {output / (mode + '.log')}")
        rows = [json.loads(line) for line in (dest / "results.jsonl").read_text().splitlines()]
        if len(rows) != 215 or {r["task_id"] for r in rows} != set(instructions):
            raise ValueError(f"Incomplete {mode} task coverage")
        for row in rows:
            if row["instruction"] != instructions[row["task_id"]] or row["interaction_mode"] != mode:
                raise ValueError(f"Instruction or mode mismatch for {row['task_id']}")
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(zip(("hybrid", "gui_only"), pool.map(evaluate, ("hybrid", "gui_only"))))


def generate_eval(args, rollout_id, data_source, data_system_client=None, *, evaluation=False):
    import ray
    from relax.engine.rollout.base_types import RolloutFnEvalOutput

    if not evaluation or args.num_rollout != 0 or rollout_id != 0:
        raise ValueError("Bench215 is an initial-checkpoint evaluation")
    run = Path(args.eval_config).parent
    phone_host = os.environ["MOBILEGYM_POOL_HOST"]
    model_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/v1"
    worker = ray.remote(num_cpus=0, max_retries=0, resources={f"node:{phone_host}": 0.001})(run_on_phone_host)
    modes = ray.get(worker.remote(str(run), model_url))
    data = {}
    metrics = {}
    for mode, rows in modes.items():
        dataset = "mobilegympp_bench215_" + mode
        rewards = [int(r["success"]) for r in rows]
        data[dataset] = {"rewards": rewards, "num_prompts": len(rows), "num_valid_prompts": len(rows)}
        stem = f"eval/{dataset}/"
        metrics.update({stem + "heldout_acc": sum(rewards) / len(rows), stem + "successful": sum(rewards),
                        stem + "observed_episodes": len(rows), stem + "errors": sum(bool(r["error"]) for r in rows),
                        stem + "judge_errors": sum(bool(r["judge_error"]) for r in rows),
                        stem + "mean_actions": sum(r["steps"] for r in rows) / len(rows)})
    return RolloutFnEvalOutput(data=data, metrics=metrics)


def log_eval(rollout_id, args, data, extra_metrics):
    from relax.utils import tracking_utils

    metrics = {**extra_metrics, "eval/step": 0}
    tracking_utils.log(args, metrics, step_key="eval/step")
    path = Path(args.eval_config).parent / "metrics/bench215.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n")
    return True
