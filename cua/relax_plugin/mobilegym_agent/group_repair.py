"""Train-only review of eight complete episodes against their task verifier."""

import copy
from datetime import datetime
import gzip
import json
import math
import re

from bench_env.task.judge import StateComparator
from mobilegym_agent import repair
from mobilegym_agent.rollout_records import atomic_json


BOOLEAN_SOURCES = {"xianyu.items.inspected": "验货宝", "xianyu.items.freeShipping": "包邮"}
REPORT_FIELD = "wechat.messages.report_boolean"
VALUE_FIELD = "wechat.messages.report_number"
DAYS_SOURCE = "daysmatter.events.displayedDays"
# Direct store columns, plus the count displayed by Daysmatter's dayInfo().
NUMBER_SOURCES = {
    "kapi.bills.amount": ("note", "金额|多少钱", "元"),
    "luckin.products.price": ("name", "现价|价格|多少钱", "元"),
    "ctrip.hotels.price": ("name", "起价|现价|价格|多少钱", "元"),
    "ctrip.hotels.score": ("name", "评分|多少分", "分"),
    "douban.subjects.rating": ("title", "评分|多少分", "分"),
    "xianyu.items.price": ("model", "售价|现价|价格|多少钱", "元"),
    DAYS_SOURCE: ("title", "过了多少天|还有几天|还有多少天", "天"),
}


def group_key(session_ids):
    return repair.digest(sorted(session_ids))


def _brief(value):
    if isinstance(value, str):
        return value[:250]
    if isinstance(value, list):
        return [_brief(v) for v in value[:4]]
    if isinstance(value, dict):
        return {k: _brief(v) for k, v in value.items()
                if k not in repair.VOLATILE and k not in {"avatar", "images", "icon", "messages"}
                and not isinstance(v, (dict, list))}
    return value


def _bound_item(task, ev, source):
    keyword = BOOLEAN_SOURCES.get(source)
    text = task.description
    app, table, key = source.split(".")
    if not {app, "wechat"}.issubset(task.apps):
        return None
    if keyword:
        selector = "model"
        if keyword not in text or not re.search(r"有没有|有无|是否|支不支持|包不包邮|能不能", text):
            return None
    else:
        selector, goal, _ = NUMBER_SOURCES[source]
        if not re.search(goal, text) or re.search(r"合计|平均|最高|最低|最便宜|一共|差价|原价", text):
            return None
    if "微信" not in text:
        return None
    contact = ((task.record["verify"].get("extra_checks") or {}).get("wechat") or {}).get("contact")
    if not contact or contact not in text or not re.search(r"告诉|告知|发给|发.{0,6}消息|汇报|通知", text):
        return None
    items = []
    for state in ("before", "after"):
        rows = ev[state]["apps"].get(app, {}).get(table, [])
        matches = [r for r in rows if isinstance(r, dict) and isinstance(r.get(selector), str)
                   and len(r[selector].strip()) >= 2
                   and re.search(r"(?<![a-zA-Z0-9])" + re.escape(r[selector]) + r"(?![a-zA-Z0-9])", text, re.I)]
        if len(matches) != 1 or not matches[0].get("id"):
            return None
        item = matches[0]
        if source == DAYS_SOURCE:
            # Mirrors Apps/Daysmatter/utils/dayMath.ts under the task-local frozen clock.
            stamp = (task.record.get("init") or {}).get("simulated_time")
            if not isinstance(stamp, str) or type(item.get("targetDate")) is not int or type(item.get("plusOne")) is not bool:
                return None
            try:
                clock = datetime.fromisoformat(stamp)
            except ValueError:
                return None
            if clock.tzinfo is None:
                clock = clock.replace(tzinfo=repair.DEVICE_TZ)
            diff = item["targetDate"] // 86400000 - int(clock.timestamp()) // 86400
            if item.get("archived") or (diff > 0 and "过了" in text) or (diff < 0 and "还有" in text):
                return None
            item = dict(item, displayedDays=abs(diff) + int(diff < 0 and item["plusOne"]))
        value = item.get(key)
        if keyword and type(value) is not bool:
            return None
        if not keyword and (type(value) not in (int, float) or not math.isfinite(value)):
            return None
        items.append(item)
    before, after = items
    if (before.get("id"), before[key]) != (after.get("id"), after[key]):
        return None
    return after, contact


def _number_verdict(task, ev, rule):
    source = rule["source"]
    binding = _bound_item(task, ev, source)
    if not binding:
        return None
    item, contact = binding
    expected = item[source.rsplit(".", 1)[-1]]
    unit = NUMBER_SOURCES[source][2]
    rows = repair.eligible_rows(ev, "wechat.messages", task, {"recipient": contact})
    pieces = [str(r["content"]).replace(",", "").replace("，", " ") for _, r in rows]
    number = r"(?<![0-9.])(\d+(?:\.\d+)?)"
    amounts = [float(v) for s in pieces for v in re.findall(number + r"\s*" + unit, s)]
    if any(v == expected for v in amounts):
        return True
    label = item[NUMBER_SOURCES[source][0]]
    if len(pieces) == 1 and pieces[0].strip(" 。！“”「」") == label:
        return False
    # Multiple numbers, Chinese numerals, or corrections need interpretation.
    if len(pieces) == len(amounts) == 1 and not re.search(r"[零一二三四五六七八九十百千万两]+[元分天]|原价|优惠|折扣|不是|更正", pieces[0]):
        return False
    return None


def _admit_number(task, episodes, rule):
    source = rule["source"]
    if not all(_bound_item(task, ev, source) for ev in episodes):
        return False, "ambiguous_numeric_source"
    for ev in episodes:
        if not ev["raw_reward"]:
            continue
        item, recipient = _bound_item(task, ev, source)
        label, _, unit = NUMBER_SOURCES[source]
        key = source.rsplit(".", 1)[-1]
        value = item[key]
        for shift in (0, 1):
            for delta in (0, 1):
                ctrl = copy.deepcopy(ev)
                app, table, _ = source.split(".")
                for state in ("before", "after"):
                    obj = next(r for r in ctrl[state]["apps"][app][table] if r["id"] == item["id"])
                    if source == DAYS_SOURCE:
                        obj["targetDate"] += shift * 86400000 * (-1 if "过了" in task.description else 1)
                    else:
                        obj[key] = value + shift
                rows = repair.eligible_rows(ctrl, "wechat.messages", task, {"recipient": recipient})
                if len(rows) != 1 or not isinstance(rows[0][0].get("id"), str):
                    return False, "ambiguous_control_message"
                msg = rows[0][0]
                msg["content"] = f"{item[label]}，{value + shift + delta:g}{unit}。"
                if not repair.baseline(ctrl, task) or _number_verdict(task, ctrl, rule) is not (delta == 0):
                    return False, "numeric_control_failed"
                msg["id"] += "_neutral"
                if not repair.baseline(ctrl, task) or _number_verdict(task, ctrl, rule) is not (delta == 0):
                    return False, "neutral_control_failed"
        return True, "accepted"
    return False, "no_positive_control"


def _reported_polarity(text, keyword):
    """Return True/False, 'unconfirmed', or None for an unsupported phrasing."""
    text = str(text).strip()
    if re.search(r"不是不|并非不|不是没有|并非没有|不可能不|才怪|[“”「」]", text):
        return None
    if re.search(r"[?？].{0,8}(?:有|支持|是|不)", text):
        return None
    mentions = [p for p in re.split(r"[，,。；;！!\n]", text) if keyword in p]
    if not mentions:
        return None
    answers = set()
    for part in mentions:
        if re.search(r"之前|原先|一开始|起初|后来|其实|最终|更正", text):
            return None
        if re.search(r"没(?:有)?(?:直接)?(?:看到|查到|确认)|不确定|尚未确认|无法确认|未能确认|需.{0,5}确认", part):
            answers.add("unconfirmed")
        elif re.search(r"有没有|是否|[?？]|吗", part):
            return None
        elif re.search(r"(?:没有|不支持|未开通|未开启|不提供|无|不)" + keyword, part):
            answers.add(False)
        elif re.search(r"(?:有|支持|提供|已开通|已开启|带有|带)" + keyword, part) or re.search(keyword + r"(?:服务)?(?:是有的|已开通|已开启|可用)", part):
            answers.add(True)
        elif keyword == "包邮" and re.fullmatch(r"(?:这款|该商品)?包邮(?:的)?", part):
            answers.add(True)
    if len(answers) != 1:
        return None
    return answers.pop()


def _report_verdict(task, ev, rule):
    binding = _bound_item(task, ev, rule["source"])
    if not binding:
        return None
    item, contact = binding
    expected = item[rule["source"].rsplit(".", 1)[-1]]
    keyword = BOOLEAN_SOURCES[rule["source"]]
    rows = repair.eligible_rows(ev, "wechat.messages", task, {"recipient": contact})
    messages = [row["content"] for _, row in rows if keyword in str(row["content"])]
    if not messages:
        return None
    answers = [_reported_polarity(m, keyword) for m in messages]
    if expected in answers:
        # Conflicting claims or unparsed paraphrases do not justify a demotion.
        return True
    if any(a is None for a in answers):
        return None
    return False


def _admit_report(task, episodes, rule):
    if not all(_bound_item(task, ev, rule["source"]) for ev in episodes):
        return False, "ambiguous_source_or_recipient"
    for ev in episodes:
        if not ev["raw_reward"]:
            continue
        item, contact = _bound_item(task, ev, rule["source"])
        key = rule["source"].rsplit(".", 1)[-1]
        word = BOOLEAN_SOURCES[rule["source"]]
        for truth in (True, False):
            prefix = str(item["model"])
            good = [f"{prefix}有{word}服务。", f"{prefix}支持{word}。"] if truth else [
                f"{prefix}没有{word}服务。", f"{prefix}不支持{word}。"]
            for message, wanted in [(s, True) for s in good] + [
                (f"{prefix}{'不支持' if truth else '支持'}{word}。", False),
                (f"{prefix}没有直接看到{word}的信息，需要进一步查看详情确认。", False)]:
                control = copy.deepcopy(ev)
                for state in ("before", "after"):
                    target = next(r for r in control[state]["apps"]["xianyu"]["items"] if r["id"] == item["id"])
                    target[key] = truth
                    if "tags" in target:
                        target["tags"] = [t for t in target["tags"] if t != word] + ([word] if truth else [])
                rows = repair.eligible_rows(control, "wechat.messages", task, {"recipient": contact})
                if len(rows) != 1 or not isinstance(rows[0][0].get("id"), str):
                    return False, "ambiguous_control_message"
                rows[0][0]["content"] = message
                if not repair.baseline(control, task) or _report_verdict(task, control, rule) is not wanted:
                    return False, "report_control_failed"
                rows[0][0]["id"] += "_neutral"
                if _report_verdict(task, control, rule) is not wanted or not repair.baseline(control, task):
                    return False, "neutral_control_failed"
        return True, "accepted"
    return False, "no_positive_control"


def _prompt(task, episodes, outcomes, patch):
    pool, keys, refs = {}, {}, []
    def intern(view):
        digest = repair.digest(view)
        if digest not in keys:
            keys[digest] = str(len(pool) + 1)
            pool[keys[digest]] = view
        return keys[digest]
    for index, (ev, reward) in enumerate(zip(episodes, outcomes, strict=True), 1):
        after = ev["after"]["apps"]
        added = {p: [r for _, r in rows] for p, rows in repair.new_entities(ev).items() if rows}
        final = {}
        for app, store in after.items():
            if not isinstance(store, dict):
                continue
            for key, rows in store.items():
                if not isinstance(rows, list):
                    continue
                matches = [r for r in rows if isinstance(r, dict) and any(
                    isinstance(v, str) and 2 <= len(v) <= 100 and v.casefold() in task.description.casefold()
                    for k, v in r.items() if k not in {"id", "type", "status"})]
                if matches:
                    final[f"{app}.{key}"] = [_brief(r) for r in matches[:3]]
        diffs = StateComparator.diff_states(ev["before"]["apps"], after)
        if ev["before"].get("os") or ev["after"].get("os"):
            final["os"] = ev["after"].get("os", {})
            diffs.extend(StateComparator.diff_states(ev["before"].get("os", {}), ev["after"].get("os", {}), "os"))
        delta = [{"path": d["path"], "before": _brief(d["init"]), "after": _brief(d["curr"])}
                 for d in sorted(diffs, key=lambda d: d["path"])
                 if d["path"].rsplit(".", 1)[-1] not in repair.VOLATILE | {"_order"}]
        facts = {}
        for source in (*BOOLEAN_SOURCES, *NUMBER_SOURCES):
            binding = _bound_item(task, ev, source)
            if binding:
                obj, _ = binding
                label = "model" if source in BOOLEAN_SOURCES else NUMBER_SOURCES[source][0]
                facts[source] = {"object": obj[label], "property": BOOLEAN_SOURCES.get(source, source),
                                 "value": obj[source.rsplit(".", 1)[-1]]}
        refs.append({"episode": index, "old_reward": reward, "terminal_business_facts": facts,
                     "new_business_records": added, "final_env_ref": intern(final),
                     "final_route": ev["after"].get("route"), "diff_ref": intern({"changes": delta[:18], "total": len(delta)}),
                     "checks_ref": intern([{k: c.get(k) for k in ("field", "passed")} for c in ev.get("original_checks", [])])})
        if any(a.get("source") == "answer" for a in task.record["verify"].get("assertions", [])):
            refs[-1]["final_answer"] = ev.get("answer")
    source_paths = sorted({path for ep in refs for path in ep["terminal_business_facts"]})
    ops = {}
    for path in source_paths:
        ops[f"R{len(ops)+1}"] = {"field": REPORT_FIELD if path in BOOLEAN_SOURCES else VALUE_FIELD, "source": path}
    fields = sorted({path+"."+k for ep in refs for path, rows in ep["new_business_records"].items()
                     for row in rows for k in row})
    for i, field in enumerate(fields, 1):
        ops[f"F{i}"] = {"field": field}
    return {"instruction": task.description, "old_verifier": {k: task.record["verify"].get(k)
            for k in ("expected_changes", "assertions", "extra_checks")}, "active_rules": patch["rules"],
            "evidence_by_ref": pool, "compare_these_eight_episodes": refs,
            "patch_operations": ops,
            "audit_question": "逐条对照终态业务事实和各轨迹实际新增的内容。哪一条拿到1，却没有完成题意？如果有，给出能抓住它的断言。"}


def _admit(task, episodes, candidate):
    if not isinstance(candidate, dict) or candidate.get("abstain") is True:
        return None, "abstained"
    field = candidate.get("field")
    if field == REPORT_FIELD and isinstance(candidate.get("source"), str) and candidate["source"] in BOOLEAN_SOURCES:
        rule = {"field": field, "source": candidate["source"]}
        ok, reason = _admit_report(task, episodes, rule)
    elif field == VALUE_FIELD and isinstance(candidate.get("source"), str) and candidate["source"] in NUMBER_SOURCES:
        rule = {"field": field, "source": candidate["source"]}
        ok, reason = _admit_number(task, episodes, rule)
    elif isinstance(field, str) and "value" in candidate:
        rule = {"field": field, "value": candidate["value"]}
        if field == "wechat.messages.content":
            literal = repair.wechat_literal(task)
            if literal is None:
                return None, "unbound_message"
            rule["recipient"] = literal[1]
        ok, reason = repair.admit([ev for ev in episodes if ev["raw_reward"]], rule, task, goal_audit=True)
    else:
        return None, "unbound_rule"
    return (rule if ok else None), reason


def review(first, outcomes, task, root):
    """Called under the existing per-task lock. Publish only admitted rules."""
    ids = [m["session_id"] for m in first]
    key = group_key(ids)
    journal = root / "groups" / (key + ".json")
    if journal.is_file():
        old = json.loads(journal.read_bytes())
        scores = dict(zip(old["session_ids"], old["rewards"], strict=True))
        return [scores[s] for s in ids], old
    registry = root / "patches" / (task.id + ".json")
    patch = json.loads(registry.read_bytes()) if registry.exists() else {"version": 0, "rules": []}
    episodes = []
    for sid, raw in zip(ids, outcomes, strict=True):
        path = root / "evidence" / (sid + ".json.gz")
        if raw not in (0, 1) or not path.exists():
            break
        with gzip.open(path, "rt") as f:
            ev = json.load(f)
        if ev["task"] != task.id or ev["raw_reward"] != raw:
            raise ValueError(f"Unmatched group repair evidence for {sid}")
        episodes.append(ev)
    queried = len(episodes) == len(ids) == 8
    accepted, reason, response = False, "incomplete_evidence", {}
    corrected = list(outcomes)
    if queried:
        prompt = _prompt(task, episodes, outcomes, patch)
        response = repair.request_model(root, key, prompt, timeout=1800)
        if "error" in response:
            raise RuntimeError(f"Frozen verifier worker failed: {response['error']}")
        try:
            candidate = json.loads(response["text"].strip().removeprefix("\x60\x60\x60json").removesuffix("\x60\x60\x60").strip())
        except (ValueError, KeyError):
            candidate = None
        choice = candidate.get("operation") if isinstance(candidate, dict) else None
        proposal = prompt["patch_operations"].get(choice) if isinstance(choice, str) else None
        if proposal is not None and "source" not in proposal:
            proposal = dict(proposal, value=candidate.get("value"))
        rule, reason = _admit(task, episodes, proposal)
        if "skipped" in response:
            reason = response["skipped"]
        if rule is not None and rule not in patch["rules"]:
            patch = {"version": patch["version"] + 1, "rules": [*patch["rules"], rule]}
            atomic_json(registry, patch)
            accepted = True
        for i, ev in enumerate(episodes):
            for rule in patch["rules"]:
                if rule["field"] == REPORT_FIELD:
                    passed = _report_verdict(task, ev, rule)
                elif rule["field"] == VALUE_FIELD:
                    passed = _number_verdict(task, ev, rule)
                else:
                    passed = repair.patch_passes(ev, rule, task)
                if passed is False:
                    corrected[i] = 0.0
    else:
        # A missing observation cannot establish a score for a complete review.
        corrected = [None] * len(ids)
    row = {"task_id": task.id, "group_id": first[0].get("group_id"), "session_ids": ids,
           "raw_rewards": outcomes, "rewards": corrected, "patch": patch, "eligible": queried,
           "queried": queried and "skipped" not in response, "accepted": accepted, "reason": reason,
           "flips": sum(a == 1 and b == 0 for a, b in zip(outcomes, corrected)),
           "input_tokens": response.get("input_tokens", 0), "output_tokens": response.get("output_tokens", 0)}
    atomic_json(journal, row)
    return corrected, row
