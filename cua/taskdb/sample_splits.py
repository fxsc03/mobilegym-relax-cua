"""Fixed train512 / heldout128 split from registry_train.jsonl (docs/specs/phase-1.md step 1.6).

    python3 sample_splits.py --registry $S/taskdb_v1/registry_train.jsonl --out-dir configs [--seed 20261022]

Pool = tasks that are not verifier_weak, not fs_dependent, and passed verify_init (reward 0 on the
initial state, no setup error). Strata = primary app (apps[0]) x single/cross-app x write_tool_reachable
(tool_reachable is "all" for every OM2 RL task at dfae35b, so it would not stratify anything).
640 tasks are drawn by proportional allocation (largest remainder, every stratum with >= 1 task in the
pool is eligible), then 128 of them go to heldout by the same allocation inside the drawn set.
Writes train512.json, heldout128.json and sampling_report.md; refuses to overwrite existing splits.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def stratum(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["apps"][0], "cross" if row["cross_app"] else "single", row["write_tool_reachable"]


def allocate(sizes: dict[Any, int], total: int) -> dict[Any, int]:
    """Largest-remainder proportional allocation, capped by stratum size."""

    population = sum(sizes.values())
    quotas = {key: total * size / population for key, size in sizes.items()}
    counts = {key: min(sizes[key], int(quota)) for key, quota in quotas.items()}
    order = sorted(sizes, key=lambda key: (quotas[key] - int(quotas[key]), sizes[key]), reverse=True)
    while sum(counts.values()) < total:
        progressed = False
        for key in order:
            if sum(counts.values()) >= total:
                break
            if counts[key] < sizes[key]:
                counts[key] += 1
                progressed = True
        if not progressed:
            raise ValueError("pool smaller than requested sample")
    return counts


def table(title: str, groups: list[tuple[str, list[dict[str, Any]]]], key) -> list[str]:
    values = sorted({key(row) for _, rows in groups for row in rows}, key=str)
    lines = [f"### {title}", "", "| " + " | ".join(["value", *[name for name, _ in groups]]) + " |",
             "| " + " | ".join(["---"] + ["---:"] * len(groups)) + " |"]
    for value in values:
        counts = [sum(key(row) == value for row in rows) for _, rows in groups]
        lines.append("| " + " | ".join([str(value), *map(str, counts)]) + " |")
    return lines + [""]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-heldout", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train_path, heldout_path = args.out_dir / f"train{args.n_train}.json", args.out_dir / f"heldout{args.n_heldout}.json"
    if not args.force and (train_path.exists() or heldout_path.exists()):
        raise SystemExit(f"{train_path} / {heldout_path} exist; the split is fixed (pass --force to rebuild deliberately)")

    rows = [json.loads(line) for line in args.registry.read_text(encoding="utf-8").splitlines() if line.strip()]
    tasks = list({row["task_id"]: row for row in rows if row["tool_config"] == "hybrid"}.values())
    exclusions = Counter()
    pool = []
    for row in tasks:
        reasons = [name for name, bad in (
            ("verifier_weak", row["verifier_weak"]),
            ("fs_dependent", row["fs_dependent"]),
            ("verify_init_failed", row["verify_init_reward"] != 0.0 or row["verify_init_error"] is not None),
        ) if bad]
        for reason in reasons:
            exclusions[reason] += 1
        if not reasons:
            pool.append(row)

    rng = random.Random(args.seed)
    by_stratum: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(pool, key=lambda item: item["task_id"]):
        by_stratum[stratum(row)].append(row)
    for members in by_stratum.values():
        rng.shuffle(members)

    total = args.n_train + args.n_heldout
    picked_counts = allocate({key: len(members) for key, members in by_stratum.items()}, total)
    picked = {key: by_stratum[key][:count] for key, count in picked_counts.items() if count}
    heldout_counts = allocate({key: len(members) for key, members in picked.items()}, args.n_heldout)
    heldout = [row for key, members in picked.items() for row in members[: heldout_counts[key]]]
    train = [row for key, members in picked.items() for row in members[heldout_counts[key]:]]
    assert len(train) == args.n_train and len(heldout) == args.n_heldout
    assert not {row["task_id"] for row in train} & {row["task_id"] for row in heldout}

    audit_path = args.registry.with_name("audit.json")
    weak_rule = json.loads(audit_path.read_text(encoding="utf-8")).get("weak_rule") if audit_path.exists() else None
    meta = {"seed": args.seed, "registry": str(args.registry), "verifier_weak_rule": weak_rule, "strata": "apps[0] x single/cross x write_tool_reachable",
            "pool": len(pool), "excluded": dict(exclusions)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, split in ((train_path, train), (heldout_path, heldout)):
        path.write_text(json.dumps({**meta, "n": len(split), "task_ids": sorted(row["task_id"] for row in split)},
                                   ensure_ascii=False, indent=1), encoding="utf-8")

    groups = [("all 2475", tasks), ("pool", pool), ("train", train), ("heldout", heldout)]
    lines = [
        "# 抽样报告：train512 / heldout128",
        "",
        f"生成：`taskdb/sample_splits.py --seed {args.seed}`，来源 `{args.registry}`。文件固定，不再改动。",
        "",
        f"- verifier_weak 规则：{weak_rule}（见 docs/reports/weak_verifiers.md）。",
        f"- 全部 {len(tasks)} 条；剔除 verifier_weak {exclusions['verifier_weak']}、fs_dependent {exclusions['fs_dependent']}、"
        f"verify_init 未通过 {exclusions['verify_init_failed']}（可重叠）→ 候选池 {len(pool)} 条，{len(by_stratum)} 个分层。",
        f"- 分层 = 主 app（apps[0]）× 单/跨 app × write_tool_reachable（tool_reachable 全是 all，不分层）；按层大小比例（最大余数法）抽 {total} 条，"
        f"再在其中按同样比例分出 heldout {args.n_heldout} 条。",
        "",
    ]
    lines += table("单 / 跨 app", groups, lambda row: "cross" if row["cross_app"] else "single")
    lines += table("tool_reachable", groups, lambda row: row["tool_reachable"])
    lines += table("write_tool_reachable", groups, lambda row: row["write_tool_reachable"])
    lines += table("主 app", groups, lambda row: row["apps"][0])
    lines += table("max_steps 区间", groups, lambda row: f"{(row['max_steps'] // 10) * 10}-{(row['max_steps'] // 10) * 10 + 9}")
    lines += table("success_source", groups, lambda row: "rejudge" if row["success_source"].get("rejudge") else "original")
    (args.out_dir / "sampling_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({**meta, "train": len(train), "heldout": len(heldout), "strata": len(by_stratum)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
