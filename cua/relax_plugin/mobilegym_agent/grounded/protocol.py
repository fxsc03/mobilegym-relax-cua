"""Prepare a real group and bind the 9B's citations to fields visible at runtime."""

import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from mobilegym_agent import repair
from . import evidence
from .checks import matches, norm, parse, source


@lru_cache(maxsize=1)
def audited_forms():
    return json.loads(Path(__file__).with_name("positive-forms.json").read_bytes())


def project_episode(task, ev):
    base = {"task": task.description, "old_verifier": task.record["verify"]}
    try:
        packet = evidence.packet(task, ev)
        delivery, refs = evidence.fields(base, packet)
    except (LookupError, TypeError, ValueError, StopIteration, OSError):
        delivery, refs = {}, {}
    # Missing a specialized extractor must not disable auditing for the rest of the pool.
    form = repair.digest([base, delivery, refs])
    correct = form in audited_forms().get(task.id, ())
    if (
        not correct
        and ev["raw_reward"] == 1
        and (
            task.id.endswith(("0333", "1205", "0492", "0725"))
            or task.description.startswith(("打开笔记。新建标题为", "打开日历。在"))
        )
    ):
        try:
            v = evidence.project(task, ev)
            correct = (
                evidence.decision(task.id[-4:], task.description, v)[0] == "correct"
            )
        except (LookupError, TypeError, ValueError, AttributeError):
            pass
    if not refs and ("然后" in task.description or len(task.apps) > 1):
        records = evidence.source_view(ev, task)["relevant_records"]
        if records:
            refs = {"查询参考记录（按相关性选择，缺项不能证明不存在）": records}
    if not any(isinstance(x, list) for x in delivery.values()):
        for path, values in repair.store_diff(ev).items():
            if isinstance(values, list) and len(repair.canonical(values)) <= 2200:
                delivery.setdefault("本次业务变化 " + path, values)
    delivery = {k: v for k, v in delivery.items() if isinstance(v, list)}
    return {"delivery": delivery, "refs": refs}, correct


def make_query(task, episodes, rewards):
    variants = {}
    positions = []
    positives = set()
    controls = set()
    for ev, r in zip(episodes, rewards, strict=True):
        if ev is None:
            positions.append(None)
            continue
        try:
            obj, good = project_episode(task, ev)
        except (
            LookupError,
            ValueError,
            TypeError,
            AttributeError,
            StopIteration,
            OSError,
        ) as exc:
            import logging

            logging.getLogger(__name__).warning(
                "Unavailable business projection for %s: %s", task.id, exc
            )
            positions.append(None)
            continue
        v = next((k for k, x in variants.items() if x == obj), None)
        if v is None:
            v = f"V{len(variants)+1}"
            variants[v] = obj
        positions.append(v)
        if r == 1:
            positives.add(v)
            if good:
                controls.add(v)
    ds = {
        name: f"D{i+1}"
        for i, name in enumerate(
            sorted({k for o in variants.values() for k in o["delivery"]})
        )
    }
    ss = {
        name: f"S{i+1}"
        for i, name in enumerate(
            sorted({k for o in variants.values() for k in o["refs"]})
        )
    }
    facts = {}
    results = {}
    for v, obj in variants.items():
        ref = {ss[k]: x for k, x in obj["refs"].items()}
        ri = next((k for k, x in facts.items() if x == ref), None)
        if ri is None:
            ri = f"R{len(facts)+1}"
            facts[ri] = ref
        results[v] = {
            "交付": {ds[k]: x for k, x in obj["delivery"].items()},
            "事实表": ri,
        }
    q = {
        "原题": task.description,
        "原verifier": task.record["verify"],
        "字段含义": {v: k for k, v in (ds | ss).items()},
        "查询事实": facts,
        "八条原始轨迹": list(zip(positions, rewards)),
        "需审查的原正奖励": sorted(positives),
        "实际结果": results,
    }
    return q, variants, positions, controls


def rows_for(q, raw):
    rows = parse(raw)
    valid = []
    retry = False
    for r in rows or []:
        if not isinstance(r, list) or len(r) != 6:
            retry = True
            continue
        v, cl, key, quote, keys, reason = r
        if (
            not all(isinstance(s, str) for s in (v, cl, key, reason))
            or v not in q["需审查的原正奖励"]
        ):
            retry = True
            continue
        fields = q["实际结果"][v]["交付"]
        refs = source(q, v)
        if keys == [q["实际结果"][v]["事实表"]] and len(refs) <= 1:
            keys = list(refs)
        if not (
            norm(cl)
            and norm(cl) in norm(q["原题"])
            and key in fields
            and isinstance(keys, list)
            and all(isinstance(k, str) and k in refs for k in keys)
            and matches(quote, fields[key])
            and reason.strip()
        ):
            retry = True
            continue
        if re.search(
            "完全符合|完整匹配|没有违反|未违反|无违规", reason
        ) and not re.search("不完全|未完全|没有完全|但|然而|缺少|遗漏|错误|相反|不符|不一致", reason):
            continue
        valid.append((v, cl, key, quote, tuple(sorted(set(keys))), reason))
    return valid, rows is None or retry


def proposals(q, rows):
    grouped = defaultdict(list)
    used = set()
    for v, cl, key, quote, sk, reason in rows:
        if v in used:
            continue
        used.add(v)
        grouped[cl, key, sk].append({"v": v, "quote": quote, "reason": reason})
    for (cl, key, sk), claims in grouped.items():
        examples = [
            {
                "样本": v,
                "一次函数调用的完整实参": {
                    "delivery": obj["交付"].get(key),
                    "refs": {z: source(q, v)[z] for z in sk if z in source(q, v)},
                },
            }
            for v, obj in q["实际结果"].items()
        ]
        payload = {
            "原题": q["原题"],
            "原verifier": q["原verifier"],
            "核对的题面原文": cl,
            "delivery字段含义": q["字段含义"][key],
            "refs各键含义": {k: q["字段含义"][k] for k in sk},
            "八条旧判（旧分可能有错）": q["八条原始轨迹"],
            "按轨迹分开的调用示例": examples,
            "模型找到的可能反例": claims,
            "所需产物": "实现 verify(delivery, refs)。每次调用只接收上面一份完整实参；V编号和R编号不属于函数输入。判到确切违约时返回 delivery 中的对应索引，否则返回 None。",
        }
        yield {
            "key": key,
            "sources": sk,
            "clause": cl,
            "claims": claims,
            "delivery": q["字段含义"][key],
            "refs": payload["refs各键含义"],
        }, payload
