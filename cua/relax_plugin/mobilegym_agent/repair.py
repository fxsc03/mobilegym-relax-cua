"""Programmatic admission of frozen-model verifier proposals for live OM2 episodes."""

from __future__ import annotations

import base64
import copy
from datetime import datetime
import gzip
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
import unicodedata

from bench_env.task.judge import JudgeInput, StateComparator
from bench_env.task.workflows.verifier_v1 import _resolve
from om2rl import DEVICE_TZ, task_from_id
from mobilegym_agent.rollout_records import atomic_json

# Fields in the apps' persisted business objects. Targets are bound separately
# from the task instruction. Display timestamps and generated IDs are not goals.
SCHEMAS = {
    "notes.notes": ("title", "content"),
    "notes.todos": ("text", "completed"),
    "clock.alarms": ("hour", "minute", "note", "repeat", "enabled"),
    "calendar.events": ("title", "startTs", "endTs", "allDay", "reminderMinutesBefore"),
    "wechat.messages": ("recipient", "content"),
}
VOLATILE = {"updatedAt", "createdAt", "lastActiveAt", "avatar", "avatarUrl", "timestamp"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def evidence(task, channel, initial, final, answer, judge):
    def snapshot(obs):
        state = obs.state
        return {
            "apps": {app: state["apps"][app] for app in task.apps if app in state["apps"]},
            "os": {
                k: v
                for k, v in state.get("os", {}).items()
                if any(p.startswith("os." + k) for p in task.record["verify"]["expected_changes"])
                or any(a.get("source") == "os" for a in task.record["verify"]["assertions"])
            },
            "route": obs.route,
        }

    before, after = snapshot(initial), snapshot(final)
    # Keep full replay states local. The worker receives a compact projection.
    data = {
        "task": task.id,
        "channel": channel,
        "instruction": task.description,
        "before": before,
        "after": after,
        "answer": answer,
        "clean": judge.clean,
        "original_checks": judge.issues,
        "raw_reward": int(judge.success),
    }
    return base64.b64encode(gzip.compress(canonical(data).encode(), compresslevel=1)).decode()


def new_entities(ev):
    before, after = ev["before"]["apps"], ev["after"]["apps"]
    result = {}
    for path in SCHEMAS:
        if path == "wechat.messages":
            chats = _resolve(after, "wechat.chats") or []
            old = {c["id"]: c for c in _resolve(before, "wechat.chats") or []}
            me = _resolve(after, "wechat.user.wxid")
            messages = []
            for chat in chats:
                old_ids = {m.get("id") for m in old.get(chat["id"], {}).get("messages", [])}
                recipient = (chat.get("user") or {}).get("name")
                for msg in chat.get("messages", []):
                    if (
                        me
                        and msg.get("senderId") == me
                        and msg.get("type") == "text"
                        and msg.get("id") not in old_ids
                    ):
                        messages.append((msg, {"recipient": recipient, "content": msg.get("content")}))
            result[path] = messages
            continue
        old, new = _resolve(before, path), _resolve(after, path)
        if isinstance(old, list) and isinstance(new, list):
            old_ids = {r["id"] for r in old if isinstance(r, dict) and "id" in r}
            result[path] = [
                (r, {k: r.get(k) for k in SCHEMAS[path]})
                for r in new
                if isinstance(r, dict) and "id" in r and r["id"] not in old_ids
            ]
    return result


def store_diff(ev):
    values = {}
    for path, entities in new_entities(ev).items():
        for key in SCHEMAS[path]:
            vals = [row[key] for _, row in entities]
            if vals:
                values[path + "." + key] = sorted(vals, key=canonical)

    # Include other apps and edits to existing business fields in diagnosis.
    # Unrecognized fields can be proposed, but have no admission oracle in v1.
    def add_scalars(path, value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k not in VOLATILE and k not in ("id", "_order") and "avatar" not in k.lower():
                    add_scalars(path + "." + k, v)
        elif isinstance(value, (str, int, float, bool)) and len(str(value)) <= 160:
            values.setdefault(path, []).append(value)

    for d in StateComparator.diff_states(ev["before"]["apps"], ev["after"]["apps"]):
        path = d["path"]
        if any(path.startswith(k + "[") for k in SCHEMAS) or path.startswith("wechat.chats["):
            continue
        key = path.rsplit(".", 1)[-1]
        if key in VOLATILE or key in ("_order", "id") or "avatar" in path.lower():
            continue
        if d["init"] is None and isinstance(d["curr"], dict):
            path = re.sub(r"\[[^\]]+\]$", "[new]", path)
        add_scalars(path, d["curr"])
    return values


def business_initial(value):
    if isinstance(value, dict):
        return {k: business_initial(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [business_initial(v) for v in value]
    return value


def normalize(v):
    if isinstance(v, str):
        return unicodedata.normalize("NFKC", v).strip().rstrip("。").strip()
    return v


def expected_rules(task):
    """Independent task bindings. Only explicit instructions with known app semantics qualify."""
    s = task.description
    rules = {}

    def literal(field, pattern):
        match = re.search(pattern, s)
        if match:
            rules[field] = normalize(match.group(1))

    if "notes" in task.apps:
        literal("notes.notes.title", r"(?:标题(?:为|用)?|新建(?:一条)?(?:笔记|便签))\s*「([^」]+)」")
        literal("notes.notes.content", r"正文写(?:上|为)?\s*「([^」]+)」")
        if "notes.notes.content" not in rules and not re.search(
            r"查|找到|看一下|原文|读取|多少|写入|记下", s
        ):
            literal("notes.notes.content", r"正文写(?:上|为)?\s*([^「。，；\n]{1,80})[。]?$")
        literal("notes.todos.text", r"(?:待办里新增一条|新增待办)\s*「([^」]+)」")
    if "clock" in task.apps and "闹钟" in s:
        match = re.search(r"(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)", s)
        if match:
            rules.update({"clock.alarms.hour": int(match[1]), "clock.alarms.minute": int(match[2])})
        literal("clock.alarms.note", r"备注(?:为)?\s*「([^」]+)」")
        if "只响一次" in s:
            rules["clock.alarms.repeat"] = "once"
        elif "每天重复" in s:
            rules["clock.alarms.repeat"] = "daily"
    if "calendar" in task.apps:
        literal("calendar.events.title", r"(?:安排|新建(?:全天)?日程)\s*「([^」]+)」")
        match = re.search(r"(\d{4})\s*年\s*(\d+)\s*月\s*(\d+)\s*日\s*(\d+):(\d+)\s*到\s*(\d+):(\d+)", s)
        if match:
            y, m, d, h, mi, h2, mi2 = map(int, match.groups())
            for key, hour, minute in [("startTs", h, mi), ("endTs", h2, mi2)]:
                rules["calendar.events." + key] = int(
                    datetime(y, m, d, hour, minute, tzinfo=DEVICE_TZ).timestamp() * 1000
                )
        match = re.search(r"提前\s*(\d+)\s*分钟", s)
        if match:
            rules["calendar.events.reminderMinutesBefore"] = int(match[1])
    if "wechat" in task.apps:
        literal(
            "wechat.messages.content",
            r"(?:回他|回她|回复|发给[^，。、「」]{1,12}|问[^，。、「」]{1,12})\s*「([^」]+)」",
        )
    return rules


def wechat_literal(task):
    """Bind an explicitly dictated message and, if named, its addressee."""
    if "wechat" not in task.apps:
        return None
    matches = list(
        re.finditer(
            r"(?:微信[上里]?[，、\s]*)?(?:(?:给|向|跟|对)(?P<to>[\w·.]{1,18}?)\s*)?"
            r"(?:发(?:送)?(?:一条)?(?:微信|消息|信息)?|说|(?:回复|告诉|回)(?P<reply>[\w·.]{1,18}?)?)"
            r"(?:给(?P<after>[\w·.]{1,18}?))?\s*(?:[：:]\s*)?"
            r"(?:「(?P<cjk>[^」]+)」|“(?P<curly>[^”]+)”|\"(?P<ascii>[^\"]+)\"|"
            r"[，,]?\s*(?:消息)?(?:内容|正文)(?:为|是)[：:]?\s*(?P<plain>[^，。；\n「“\"]+))",
            task.description,
        )
    )
    if len(matches) != 1:
        return None
    match = matches[0]
    if (
        set(task.apps) != {"wechat"}
        and "微信" not in re.split(r"[。；\n]", task.description[: match.end()])[-1]
    ):
        return None
    body = match["cjk"] or match["curly"] or match["ascii"] or match["plain"].strip()
    named = match["to"] or match["after"] or match["reply"]
    if named in {"他", "她", "对方"}:
        named = None
    old_spec = (task.record["verify"].get("extra_checks") or {}).get("wechat") or {}
    if not named and not old_spec.get("contact"):
        # An unbound pronoun or an earlier clause can identify a recipient.
        # Only an explicitly recipient-free instruction allows any chat.
        prefix = task.description[: match.start()]
        if re.sub(r"(?:打开|在|用|微信|[，。、\s])", "", prefix) or match["reply"] in {"他", "她", "对方"}:
            return None
    return body, named or old_spec.get("contact")


def eligible_rows(ev, path, task, patch=None):
    rows = new_entities(ev).get(path, [])
    if path == "wechat.messages" and patch and "recipient" in patch:
        recipient = patch["recipient"]
        return [(obj, row) for obj, row in rows if recipient is None or row["recipient"] == recipient]
    assertions = task.record["verify"]["assertions"]
    # Bind a field to the object satisfying the existing assertion; an unrelated
    # second note or alarm must never be able to satisfy the patch.
    selectors = [
        a["expected"]
        for a in assertions
        if a.get("op") == "new_contains" and a.get("path") == path and isinstance(a.get("expected"), dict)
    ]
    if len(selectors) == 1:
        return [(obj, row) for obj, row in rows if all(obj.get(k) == v for k, v in selectors[0].items())]
    if path == "wechat.messages":
        contact = ((task.record["verify"].get("extra_checks") or {}).get("wechat") or {}).get("contact")
        return [(obj, row) for obj, row in rows if contact and row["recipient"] == contact]
    return []


def patch_passes(ev, patch, task):
    path, key = patch["field"].rsplit(".", 1)
    targets = eligible_rows(ev, path, task, patch)
    if "recipient" in patch:
        return any(row[key] == patch["value"] for _, row in targets)
    return any(normalize(row[key]) == normalize(patch["value"]) for _, row in targets)


def judge_episode(ev, task):
    def obs(s):
        return SimpleNamespace(state={"apps": s["apps"], "os": s["os"]}, route=s["route"])

    return task.evaluate(
        JudgeInput(init_obs=obs(ev["before"]), last_obs=obs(ev["after"]), answer=ev["answer"])
    )


def baseline(ev, task):
    result = judge_episode(ev, task)
    return result.judge_error is None and result.success


def mutated_value(value, key):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        if key == "hour":
            return (value + 1) % 24
        if key == "minute":
            return (value + 1) % 60
        return value + (60000 if key in ("startTs", "endTs") else 1)
    if key == "repeat":
        return "once" if value == "daily" else "daily"
    return "对照样本" if value != "对照样本" else "另一项"


def admit(ev_list, proposal, task, *, goal_audit=False, refinement=None):
    field = proposal.get("field")
    oracle = expected_rules(task)
    if goal_audit and field == "wechat.messages.content":
        literal = wechat_literal(task)
        if literal is None:
            return False, "no_independent_binding"
        text, recipient = literal
        if proposal.get("value") != text or proposal.get("recipient") != recipient:
            return False, "spec_value_mismatch"
        oracle[field] = normalize(text)
    if not isinstance(field, str) or field not in oracle:
        return False, "no_independent_binding"
    value = proposal.get("value")
    if type(value) is not type(oracle[field]) or normalize(value) != oracle[field]:
        return False, "spec_value_mismatch"
    path, key = field.rsplit(".", 1)
    good = [ev for ev in ev_list if patch_passes(ev, proposal, task)]
    bad = [ev for ev in ev_list if not patch_passes(ev, proposal, task)]
    if not ev_list or not all(baseline(ev, task) for ev in ev_list):
        return False, "no_replayable_counterexample"
    if not goal_audit and (not good or not bad):
        return False, "no_replayable_counterexample"
    if not good:
        # Even a weak checker can give every naturally wrong message a 1.
        # Construct a positive control by changing only the targeted field.
        for ev in bad:
            control = copy.deepcopy(ev)
            targets = eligible_rows(control, path, task, proposal)
            if len(targets) != 1:
                return False, "ambiguous_target"
            targets[0][0][key] = value
            if not baseline(control, task) or not patch_passes(control, proposal, task):
                return False, "positive_control_failed"
            good.append(control)
    for witness in good:
        corrupt = copy.deepcopy(witness)
        targets = eligible_rows(corrupt, path, task, proposal)
        if len(targets) != 1:
            return False, "ambiguous_target"
        obj = targets[0][0]
        replacements = [mutated_value(value, key)]
        if goal_audit and (field == "wechat.messages.content"
                           or (refinement == "targeted" and field == "notes.notes.content")):
            replacements.append("更正：我不是说“" + value + "”")
        for replacement in replacements:
            obj[key] = replacement
            if baseline(corrupt, task) and not patch_passes(corrupt, proposal, task):
                break
        else:
            return False, "core_mutation_failed"
        neutral = copy.deepcopy(witness)
        obj = eligible_rows(neutral, path, task, proposal)[0][0]
        # Rename only the freshly-created entity's opaque ID; both versions
        # must still accept it. Cross-object IDs referenced by the task are kept.
        if not isinstance(obj.get("id"), str):
            return False, "no_neutral_mutation"
        obj["id"] += "_mutation_control"
        if not baseline(neutral, task) or not patch_passes(neutral, proposal, task):
            return False, "neutral_mutation_failed"
    return True, "accepted"


def request_model(root, group_key, prompt, timeout=240):
    path = root / "requests" / (group_key + ".request")
    atomic_json(path, prompt)
    reply = path.with_suffix(".response")
    deadline = time.monotonic() + timeout
    while not reply.exists():
        if time.monotonic() >= deadline:
            return {"error": "repair worker timed out"}
        time.sleep(0.4)
    return json.loads(reply.read_text())


def repair_group(sessions, outcomes, run_dir):
    first = [next(iter(s.values())) for s in sessions]
    task_ids = {m["task_id"] for m in first}
    if len(task_ids) != 1:
        raise ValueError("repair group contains multiple tasks")
    tid = first[0]["task_id"]
    task = task_from_id(tid)
    root = run_dir / "repair"
    group_key = digest([m["session_id"] for m in first])
    lock_path = root / "locks" / (tid + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mode = os.environ.get("MOBILEGYM_GROUNDED_REPAIR")
        if mode in ("1", "direct", "native", "structured", "structured-local"):
            from mobilegym_agent.grounded.online import review
            return review(first, outcomes, task, root, mode="grounded" if mode == "1" else mode)
        if os.environ.get("MOBILEGYM_GROUP_REPAIR") == "1":
            from mobilegym_agent.group_repair import review
            return review(first, outcomes, task, root)
        return _repair_locked(first, outcomes, tid, task, root, group_key)


def probe_old_verifier(task, ev, probed):
    """Report only changes that the unpatched verifier demonstrably accepts."""
    probes = []
    for path, entries in new_entities(ev).items():
        if len(entries) != 1:
            continue
        obj, fields = entries[0]
        for key, value in fields.items():
            if key not in obj or type(value) not in (str, bool, int):
                continue
            field = path + "." + key
            if field in probed:
                continue
            probed.add(field)
            if isinstance(value, str) and key != "repeat":
                replacement = "另一个值" if value != "另一个值" else "其他值"
            else:
                replacement = mutated_value(value, key)
            replacements = [replacement]
            if field == "wechat.messages.content" and isinstance(value, str):
                # Also challenge substring-only verifiers while retaining their trigger words.
                replacements.append("不是" + value)
            changed = copy.deepcopy(ev)
            target = new_entities(changed)[path][0][0]
            for replacement in replacements:
                target[key] = replacement
                if baseline(changed, task):
                    probes.append({"field": field, "before": value, "after": replacement, "old_reward": 1})
                    break
    return probes


def goal_request(task, episodes, outcomes):
    verify = task.record["verify"]
    views = []
    for ev, reward in zip(episodes, outcomes):
        view = {"old_reward": reward}
        if ev is not None:
            view["added"] = {
                path: [row for _, row in entries] for path, entries in new_entities(ev).items() if entries
            }
            view["checks"] = [
                {"field": check["field"], "passed": check["passed"]}
                for check in ev.get("original_checks", [])
                if "passed" in check
            ]
        views.append(view)
    probes = []
    probed = set()
    for ev in episodes:
        if ev is not None and ev["raw_reward"] == 1:
            probes.extend(probe_old_verifier(task, ev, probed))
    return {
        "instruction": task.description,
        "verifier": {k: verify.get(k) for k in ("expected_changes", "assertions", "extra_checks")},
        "episodes": views,
        "single_field_probes": probes,
        "candidate_fields": sorted({probe["field"] for probe in probes}),
    }


def _repair_locked(first, outcomes, tid, task, root, group_key):
    journal = root / "groups" / (group_key + ".json")
    if journal.exists():
        recorded = json.loads(journal.read_text())
        return recorded["rewards"], recorded
    goal_audit = os.environ.get("MOBILEGYM_GOAL_AUDIT") == "1"
    evidence_by_session = {}
    for m, reward in zip(first, outcomes):
        if reward == 1 or (goal_audit and reward == 0):
            path = root / "evidence" / (m["session_id"] + ".json.gz")
            if path.exists():
                with gzip.open(path, "rt") as source:
                    ev = json.load(source)
                if ev["task"] == tid and ev["raw_reward"] == reward:
                    evidence_by_session[m["session_id"]] = ev
    episodes = [evidence_by_session.get(m["session_id"]) for m in first]
    passed = [ev for ev in episodes if ev is not None and ev["raw_reward"] == 1]
    saved = root / "patches" / (tid + ".json")
    proposal = json.loads(saved.read_text()) if saved.exists() else None
    row = {
        "task_id": tid,
        "group_id": first[0].get("group_id"),
        "raw_rewards": outcomes,
        "eligible": False,
        "queried": False,
        "accepted": False,
        "input_tokens": 0,
        "output_tokens": 0,
        "reason": "existing_patch" if proposal else "insufficient_passes",
    }
    prompt = None
    fields = set()
    refinement = None
    if len(passed) != outcomes.count(1) or (
        goal_audit and any(ev is None and reward is not None for ev, reward in zip(episodes, outcomes))
    ):
        row["reason"] = "missing_evidence"
        proposal = None
    elif goal_audit and proposal is None and passed:
        row["reason"] = "no_unchecked_field_observed"
        # A single original pass suffices; independent counterfactual replay
        # can expose a missing verifier condition even with unanimous samples.
        prompt_view = goal_request(task, episodes, outcomes)
        plan_file = root.parent / "audit-refinement.json"
        if plan_file.is_file():
            from mobilegym_agent.audit_refinement import refine
            refinement = json.loads(plan_file.read_text())["method"]
            refine(prompt_view, refinement, task, episodes)
            row["refinement"] = refinement
        fields = set(prompt_view["candidate_fields"])
        if fields:
            prompt = prompt_view
    elif proposal is None and len(passed) >= 2:
        conditions = {
            digest([ev["instruction"], ev["channel"], business_initial(ev["before"]["apps"])])
            for ev in passed
        }
        if len(conditions) != 1:
            row["reason"] = "incomparable_initial_states"
        else:
            diffs = [store_diff(ev) for ev in passed]
            disagreements = {}
            for field in sorted(set().union(*(d.keys() for d in diffs))):
                variants = sorted({canonical(d.get(field, [])) for d in diffs})
                if len(variants) > 1 and max(map(len, variants)) <= 400:
                    disagreements[field] = [json.loads(v) for v in variants]
            row["reason"] = "no_business_disagreement"
            if disagreements:
                fields = set(disagreements)
                prompt = {"instruction": passed[0]["instruction"], "disagreements": disagreements}
    if prompt is not None:
        row.update(eligible=True, queried=True)
        response = request_model(root, group_key, prompt)
        row.update({k: response.get(k, 0) for k in ("input_tokens", "output_tokens")})
        row["reason"] = "worker_error" if "error" in response else "abstained"
        try:
            candidate = json.loads(
                response.get("text", "").strip().removeprefix("```json").removesuffix("```").strip()
            )
        except ValueError:
            candidate = None
        if goal_audit and isinstance(candidate, dict) and candidate.get("abstain") is not True:
            row["reason"] = "invalid_candidate"
        if (
            isinstance(candidate, dict)
            and isinstance(candidate.get("field"), str)
            and candidate["field"] in fields
        ):
            patch = {"field": candidate["field"], "value": candidate.get("value")}
            if goal_audit and patch["field"] == "wechat.messages.content":
                literal = wechat_literal(task)
                patch["recipient"] = literal[1] if literal else None
            ok, row["reason"] = admit(passed, patch, task, goal_audit=goal_audit, refinement=refinement)
            if ok:
                proposal = patch
                atomic_json(saved, proposal)
                row["accepted"] = True
    corrected = list(outcomes)
    if proposal:
        for i, (m, old) in enumerate(zip(first, outcomes)):
            if old == 1:
                corrected[i] = float(patch_passes(evidence_by_session[m["session_id"]], proposal, task))
    row.update(patch=proposal, rewards=corrected, flips=sum(a != b for a, b in zip(outcomes, corrected)))
    atomic_json(journal, row)
    return corrected, row


def log_metrics(rollout_id, args, samples, extra, rollout_time):
    """Send group-level repair metrics to the same Relax tracking task as the policy."""
    from relax.utils import tracking_utils

    directory = Path(os.environ["MOBILEGYM_RUN_DIR"])
    ids = {(s.metadata or {}).get("session_id") for s in samples}
    groups = []
    group_log = directory / "groups.jsonl"
    if os.environ.get("MOBILEGYM_GROUP_REPAIR") == "1":
        for path in (directory / "passrate/groups").glob(f"{rollout_id:05d}-*.json"):
            feedback = json.loads(path.read_bytes())
            if key := feedback.get("repair_group"):
                groups.append(json.loads((directory / "repair/groups" / (key + ".json")).read_bytes()))
    else:
        for line in (group_log.read_text().splitlines() if group_log.exists() else []):
            entry = json.loads(line)
            if "repair" in entry and ids.intersection(entry["session_ids"]):
                groups.append(entry["repair"])
    raw = [r for g in groups for r in g["raw_rewards"] if r is not None]
    new = [r for g in groups for r in g["rewards"] if r is not None]
    metrics = {
        "groups": len(groups),
        "eligible_groups": sum(g["eligible"] for g in groups),
        "model_calls": sum(g["queried"] for g in groups),
        "patches_accepted": sum(g["accepted"] for g in groups),
        "demoted_episodes": sum(g["flips"] for g in groups),
        "input_tokens": sum(g["input_tokens"] for g in groups),
        "output_tokens": sum(g["output_tokens"] for g in groups),
        "worker_errors": sum(g["reason"] == "worker_error" for g in groups),
        "raw_pass_rate": sum(raw) / len(raw) if raw else 0.0,
        "repaired_pass_rate": sum(new) / len(new) if new else 0.0,
    }
    atomic_json(directory / "repair/metrics" / f"step-{rollout_id+1:03}.json", metrics)
    values = {"repair/" + k: v for k, v in metrics.items()}
    if extra is not None:
        extra.update(values)
    else:
        tracking_utils.log(args, {**values, "rollout/step": rollout_id}, step_key="rollout/step")
    return False
