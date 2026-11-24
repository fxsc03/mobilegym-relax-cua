"""verify_init: set every RL task up on a phone and run its verifier on the initial state.

    PYTHONPATH=/opt/mgpp-src:$S/taskdb python3 verify_init.py --out $S/taskdb_runs/verify_init [--parallel 40] [--limit N]
        [--shard K/N]   # run several processes (one process is bound by one core); results.<K>.jsonl each
Resumes: tasks already present in any <out>/results*.jsonl are skipped.

Per task (one JSON line in <out>/results.jsonl):
  reward_init      verifier success on (init, init); must be 0
  checks           per-check passed flags on the initial state (guards such as ``eq null`` or
                   ``not_contains`` legitimately pass; ``positive_true`` counts the others)
  init_drift       dataset ``assertion_initials`` vs live initial state at the same paths, worst of:
                   "equal" | "unrecorded" (dataset value null: store was not hydrated when recorded) |
                   "loose" (equal after dropping timestamps/avatars/date/content fields and int/float) | "differs"
  setup_s, error
Also writes <out>/tools_by_app.json (runtime ``listTools`` per app, from the first worker).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any

from bench_env.env.mobile_gym import MobileGymEnv
from bench_env.task.judge import JudgeInput
from bench_env.task.workflows.verifier_v1 import _resolve
from om2rl import DEFAULT_RL_PATH, env_url_for, load_records, make_task

GUARD_OPS = {"not_contains", "absent"}
VOLATILE_KEYS = {"timestamp", "date", "avatar", "updatedAt", "createdAt", "content", "time", "lastActiveAt"}


def _loose(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _loose(item) for key, item in value.items() if key not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [_loose(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


DRIFT_ORDER = ["equal", "unrecorded", "loose", "differs"]


def init_drift(record: dict[str, Any], apps_init: dict[str, Any]) -> str:
    worst = 0
    for item in record["init"].get("assertion_initials") or []:
        live = _resolve(apps_init, item["path"])
        if live == item["value"] or (item["value"] is None and live in ([], {})):
            level = 0
        elif item["value"] is None:
            level = 1
        elif _loose(live) == _loose(item["value"]):
            level = 2
        else:
            level = 3
        worst = max(worst, level)
    return DRIFT_ORDER[worst]


def _positive(assertion: dict[str, Any]) -> bool:
    op = assertion.get("op", "eq")
    return op not in GUARD_OPS and not (op == "eq" and assertion.get("expected") in (None, False, [], {}))


async def run_one(env: MobileGymEnv, record: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    row: dict[str, Any] = {"task_id": record["task_id"], "apps": record["task"]["apps"]}
    task = make_task(record)
    try:
        obs = await task.setup(env)
        state = await env.get_state(required_apps=list(task.apps))
        obs = replace(obs, state=state)
        row["setup_s"] = round(time.monotonic() - started, 2)
        judge = task.evaluate(JudgeInput(init_obs=obs, last_obs=obs, answer=None))
        assertions = record["verify"]["assertions"]
        flags = [bool(issue.get("passed")) for issue in judge.issues]
        row.update(
            reward_init=1.0 if judge.success else 0.0,
            judge_error=getattr(judge, "judge_error", None),
            checks=flags,
            positive_true=sum(flag and _positive(a) for flag, a in zip(flags, assertions)),
            extra_true=sum(flags[len(assertions):]),
            clean=judge.clean,
            init_drift=init_drift(record, state.get("apps", {})),
            error=None,
        )
    except Exception as error:  # noqa: BLE001
        row.update(error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
    finally:
        try:
            task.teardown(env)
        except Exception:  # noqa: BLE001
            pass
    return row


async def dump_tools(env: MobileGymEnv, out: Path) -> None:
    tools = await env.page.evaluate(
        "() => (window.__MOBILE_GYM_TOOLS__ && window.__MOBILE_GYM_TOOLS__.listTools ? window.__MOBILE_GYM_TOOLS__.listTools() : null)"
    )
    (out / "tools_by_app_raw.json").write_text(json.dumps(tools, ensure_ascii=False), encoding="utf-8")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", default=DEFAULT_RL_PATH)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--env-url", default="https://127.0.0.1:4180")
    parser.add_argument("--parallel", type=int, default=40)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--task-ids", default=None, help="comma-separated subset")
    parser.add_argument("--shard", default=None, help="K/N: this process handles ids with index %% N == K")
    args = parser.parse_args()

    records = load_records(args.rl)
    ids = sorted(records)
    if args.task_ids:
        ids = [item.strip() for item in args.task_ids.split(",") if item.strip()]
    ids = ids[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    results_path = args.out / "results.jsonl"
    if args.shard:
        shard, n_shards = (int(part) for part in args.shard.split("/"))
        ids = [task_id for index, task_id in enumerate(ids) if index % n_shards == shard]
        results_path = args.out / f"results.{shard}.jsonl"
    done = set()
    for path in args.out.glob("results*.jsonl"):
        done |= {json.loads(line)["task_id"] for line in path.read_text().splitlines() if line.strip()}
    queue: asyncio.Queue[str] = asyncio.Queue()
    for task_id in ids:
        if task_id not in done:
            queue.put_nowait(task_id)
    total = queue.qsize()
    lock = asyncio.Lock()
    counter = {"n": 0, "nonzero": 0, "error": 0}
    started = time.monotonic()

    async def worker(index: int) -> None:
        url = env_url_for(records[ids[0]], args.env_url)
        env = MobileGymEnv(url=url, headless=True, verbose=False, viewport_size=(360, 800),
                           physical_size=(1080, 2400), device_scale_factor=3)
        await env.start()
        try:
            if index == 0 and not (args.out / "tools_by_app_raw.json").exists():
                try:
                    await dump_tools(env, args.out)
                except Exception as error:  # noqa: BLE001
                    print("tool dump failed:", error)
            while True:
                try:
                    task_id = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                record = records[task_id]
                if env_url_for(record, args.env_url) != url:
                    raise RuntimeError("all RL tasks are expected to share one simulated_time")
                row = await run_one(env, record)
                async with lock:
                    with results_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counter["n"] += 1
                    counter["nonzero"] += int(row.get("reward_init") == 1.0)
                    counter["error"] += int(row.get("error") is not None)
                    if counter["n"] % 100 == 0 or counter["n"] == total:
                        print(f"[{counter['n']}/{total}] reward_init=1: {counter['nonzero']} errors: {counter['error']} "
                              f"{time.monotonic() - started:.0f}s", flush=True)
        finally:
            await env.close()

    await asyncio.gather(*(worker(index) for index in range(min(args.parallel, max(total, 1)))))


if __name__ == "__main__":
    asyncio.run(main())
