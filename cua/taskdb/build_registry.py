"""Task library v1: registry_train.jsonl (OM2 RL, 2,475 x {hybrid, gui_only}) and registry_eval.jsonl (bench215).

    PYTHONPATH=/opt/mgpp-src:$S/taskdb python3 build_registry.py \
        --verify-init /opt/taskdb_runs/verify_init --out $S/taskdb_v1

Inputs: RL/task.jsonl, verify_init results.jsonl + tools_by_app_raw.json (runtime catalog, dfae35b),
bench215/official.json. Writes <out>/registry_train.jsonl, <out>/registry_eval.jsonl, <out>/audit.json.

Weak-verifier criteria (docs/specs/phase-1.md step 1.4) are stored separately:
  weak_only_changed      every assertion (any_of flattened) is ``op: changed``
  weak_single_assertion  exactly one top-level assertion
  weak_single_path       exactly one ``expected_changes`` path
``verifier_weak`` = OR of the criteria named by --weak-rule (default: all three, as the spec reads).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from om2rl import DEFAULT_RL_PATH, SUITE, load_records

S = "/fengxiaoshi/cua"
RL_REF = "OpenMobile-Data-v2/RL/task.jsonl"
TOOL_CONFIGS = ("hybrid", "gui_only")
WEAK_CRITERIA = ("weak_only_changed", "weak_single_assertion", "weak_single_path")


def _flat(assertion: dict[str, Any]):
    if assertion.get("op") == "any_of":
        for option in assertion.get("expected") or assertion.get("assertions") or []:
            yield from _flat(option)
    else:
        yield assertion


def weak_flags(verify: dict[str, Any]) -> dict[str, bool]:
    flat = [item for assertion in verify["assertions"] for item in _flat(assertion)]
    return {
        "weak_only_changed": bool(flat) and all(item.get("op") == "changed" for item in flat),
        "weak_single_assertion": len(verify["assertions"]) == 1,
        "weak_single_path": len(verify.get("expected_changes") or []) == 1,
    }


def reachability(apps: list[str], tool_apps: set[str]) -> str:
    covered = sum(app in tool_apps for app in apps)
    return "all" if covered == len(apps) else ("none" if covered == 0 else "partial")


def load_catalog(verify_init_dir: Path) -> tuple[set[str], set[str], set[str]]:
    tools = json.loads((verify_init_dir / "tools_by_app_raw.json").read_text(encoding="utf-8"))
    names = {tool["name"] for tool in tools}
    apps = {tool["app"] for tool in tools}
    write_apps = {tool["app"] for tool in tools if (tool.get("annotations") or {}).get("readOnlyHint") is not True}
    return names, apps, write_apps


def build_train(records, init_rows, catalog, weak_rule) -> list[dict[str, Any]]:
    tool_names, tool_apps, write_apps = catalog
    rows = []
    for raw_id in sorted(records):
        record = records[raw_id]
        task, verify = record["task"], record["verify"]
        flags = weak_flags(verify)
        init = init_rows.get(raw_id) or {}
        common = {
            "task_id": f"{SUITE}.{raw_id}",
            "source": "om2-rl",
            "dataset_id": record["dataset_id"],
            "instruction": task["instruction"],
            "apps": task["apps"],
            "cross_app": len(task["apps"]) > 1,
            "max_steps": task["max_steps"],
            "gui_required": task["gui_required"],
            "tags": task["tags"],
            "success_source": record["success_source"],
            "init_ref": f"{RL_REF}#{raw_id}/init",
            "verify_ref": f"{RL_REF}#{raw_id}/verify",
            "tool_reachable": reachability(task["apps"], tool_apps),
            "write_tool_reachable": reachability(task["apps"], write_apps),
            "candidate_tools_missing": [name for name in task["candidate_tools"] if name not in tool_names],
            "fs_dependent": "file_manager" in task["apps"]
            or any(path.startswith("os.fileSystem") for path in verify.get("expected_changes") or []),
            **flags,
            "verifier_weak": any(flags[name] for name in weak_rule),
            "has_extra_checks": bool(verify.get("extra_checks")),
            "verify_init_reward": init.get("reward_init"),
            "verify_init_error": init.get("error"),
            "init_drift": init.get("init_drift"),
            "lineage": None,
        }
        for tool_config in TOOL_CONFIGS:
            rows.append(
                {
                    **common,
                    "tool_config": tool_config,
                    "candidate_tools": task["candidate_tools"] if tool_config == "hybrid" else [],
                }
            )
    return rows


def build_eval(catalog) -> list[dict[str, Any]]:
    from bench_env.hybrid_benchmark.runner import _task_payload
    from bench_env.task.registry import TaskRegistry

    tool_names, tool_apps, write_apps = catalog
    official = json.loads(Path(S, "MobileGym-plusplus/bench215/official.json").read_text(encoding="utf-8"))
    registry = TaskRegistry()
    rows = []
    for item in official["tasks"]:
        payload = _task_payload(registry.create_task(item["task_id"]))
        common = {
            "task_id": item["task_id"],
            "source": "bench215",
            "instruction": payload["instruction"],
            "apps": payload["apps"],
            "cross_app": len(payload["apps"]) > 1,
            "max_steps": payload["max_steps"],
            "gui_required": payload["gui_required"],
            "tags": payload["tags"],
            "init_ref": f"bench_env TaskRegistry:{item['task_id']}.setup",
            "verify_ref": f"bench_env TaskRegistry:{item['task_id']}.evaluate",
            "tool_reachable": reachability(payload["apps"], tool_apps),
            "write_tool_reachable": reachability(payload["apps"], write_apps),
            "lineage": None,
        }
        for tool_config in TOOL_CONFIGS:
            rows.append(
                {
                    **common,
                    "tool_config": tool_config,
                    "candidate_tools": payload["candidate_tools"] if tool_config == "hybrid" else [],
                }
            )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl", default=DEFAULT_RL_PATH)
    parser.add_argument("--verify-init", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--weak-rule", default=",".join(WEAK_CRITERIA))
    args = parser.parse_args()

    weak_rule = [name.strip() for name in args.weak_rule.split(",") if name.strip()]
    unknown = set(weak_rule) - set(WEAK_CRITERIA)
    if unknown:
        raise SystemExit(f"unknown weak criteria: {sorted(unknown)}")
    records = load_records(args.rl)
    init_rows = {}
    for path in sorted(args.verify_init.glob("results*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                init_rows[row["task_id"]] = row
    catalog = load_catalog(args.verify_init)
    train = build_train(records, init_rows, catalog, weak_rule)
    evaluation = build_eval(catalog)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "registry_train.jsonl", train)
    write_jsonl(args.out / "registry_eval.jsonl", evaluation)

    tasks = train[:: len(TOOL_CONFIGS)]
    audit = {
        "weak_rule": weak_rule,
        "n_tasks": len(tasks),
        "train_rows": len(train),
        "eval_rows": len(evaluation),
        **{name: sum(row[name] for row in tasks) for name in (*WEAK_CRITERIA, "verifier_weak", "fs_dependent", "has_extra_checks", "cross_app")},
        "weak_any_two": sum(sum(row[name] for name in WEAK_CRITERIA) >= 2 for row in tasks),
        "weak_all_three": sum(all(row[name] for name in WEAK_CRITERIA) for row in tasks),
        "weak_only_changed_without_extra_checks": sum(row["weak_only_changed"] and not row["has_extra_checks"] for row in tasks),
        "tool_reachable": dict(Counter(row["tool_reachable"] for row in tasks)),
        "write_tool_reachable": dict(Counter(row["write_tool_reachable"] for row in tasks)),
        "tasks_with_missing_candidate_tools": sum(bool(row["candidate_tools_missing"]) for row in tasks),
        "verify_init": {
            "missing": sum(row["verify_init_reward"] is None and row["verify_init_error"] is None for row in tasks),
            "reward_1": sum(row["verify_init_reward"] == 1.0 for row in tasks),
            "error": sum(row["verify_init_error"] is not None for row in tasks),
        },
        "init_drift": dict(Counter(row["init_drift"] for row in tasks)),
        "eval_tool_reachable": dict(Counter(row["tool_reachable"] for row in evaluation[:: len(TOOL_CONFIGS)])),
    }
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
