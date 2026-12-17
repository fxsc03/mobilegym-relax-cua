"""Per-task online repair. Run generated checks only inside the frozen CPU worker."""

import gzip
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from mobilegym_agent import repair
from mobilegym_agent.group_repair import group_key
from mobilegym_agent.rollout_records import atomic_json
from . import protocol
from .checks import matches, static_problem, task_literal
from .runtime import apply, body, program

LOG = logging.getLogger(__name__)
EMPTY = {"version": 0, "rules": []}


@lru_cache(maxsize=256)
def compiled(code):
    return program(code)


def evaluate(rule, obj):
    name = rule["delivery"]
    if name not in obj["delivery"] or any(
        n not in obj["refs"] for n in rule["refs"].values()
    ):
        return None, "field_absent"
    refs = {k: obj["refs"][n] for k, n in rule["refs"].items()}
    return apply(compiled(rule["code"]), obj["delivery"][name], refs, rule["literal"])


def assess(raw, b, q, variants):
    try:
        code = body(raw)
        compiled(code)
        if static_problem(raw, b, q):
            return None, [], None
    except (TypeError, ValueError, SyntaxError) as exc:
        return None, [], str(exc)[:220]
    rule = {
        "code": code,
        "delivery": b["delivery"],
        "refs": b["refs"],
        "clause": b["clause"],
        "literal": task_literal(q, b["clause"]),
    }
    hits = []
    errors = []
    for c in b["claims"]:
        v = c["v"]
        idx, st = evaluate(rule, variants[v])
        if st == "reject":
            observed = variants[v]["delivery"][rule["delivery"]]
            proof = observed[idx] if idx >= 0 else observed
            if matches(c["quote"], proof) or (
                matches(c["quote"], observed)
                and (idx == -1 or re.search("各|共|一共|总数|总量|每个", b["clause"]))
            ):
                hits.append((v, idx))
        elif st not in ("keep", "abstain"):
            errors.append([v, st])
    return rule, hits, (str(errors) if errors and not hits else None)


def snapshot_pointer(root, tid, state):
    digest = repair.digest(state)
    path = (root / "grounded/states" / tid / (digest + ".json")).resolve()
    if not path.exists():
        atomic_json(path, state)
    return {
        "version": state["version"],
        "rules": [],
        "grounded_snapshot": str(path),
        "digest": digest,
    }


def load_state(pointer, tid):
    if "grounded_snapshot" not in pointer:
        return {"task": tid, "version": 0, "rules": {}, "controls": {}}
    path = Path(pointer["grounded_snapshot"])
    state = json.loads(path.read_bytes())
    if state["task"] != tid or repair.digest(state) != pointer["digest"]:
        raise ValueError("Invalid grounded state snapshot")
    return state


def active_matches(state, sig, positives, variants):
    matches_by_variant = {}
    for rule_id, rule in state["rules"].items():
        if (
            rule["status"] != "active"
            or sig == rule["origin"]
            or sig in rule["used_controls"]
        ):
            continue
        for v in positives:
            if v in matches_by_variant:
                continue
            idx, status = evaluate(rule, variants[v])
            if status == "reject":
                matches_by_variant[v] = ("cross", rule_id, idx)
    return matches_by_variant


def run_direct(root, req, task, key, state, episodes):
    from . import direct, native, structured

    requested_mode = req.get("mode", "direct")
    local_only = requested_mode == "structured-local"
    mode = "structured" if local_only else requested_mode
    use_native = mode == "native"
    use_structured = mode == "structured"
    use_json = use_native or use_structured
    rewards = req["raw"]
    ids = req["ids"]
    views = [
        direct.episode_view(task, ep, include_deliveries=use_json) if ep is not None else None
        for ep in episodes
    ]
    if use_structured:
        for view, episode in zip(views, episodes, strict=True):
            if view is not None:
                view["collections"] = structured.collection_changes(episode, view["changes"])
    rules = state.setdefault(f"{mode}_rules", {})
    q = direct.make_query(
        task, views, rewards, {} if use_json else rules, only_positives=use_json
    )
    if use_structured:
        q = {"task": q["task"], "reward": rewards,
             "group_changes": structured.group_changes(episodes, views, rewards),
             "env_diff": q["env_diff"], "verify": q["verify"]}
    if use_native:
        if rules:
            q["verify"] = next(iter(rules.values()))["verify"]
    positives = [i for i, ep in enumerate(episodes) if rewards[i] == 1 and ep is not None]
    eligible = len(ids) == 8 and len(positives) >= 2
    receipts = {}
    errors = []
    logs = []
    installed = []

    if not local_only and any(rule["status"] == "active" for rule in state["rules"].values()):
        old_q, variants, positions, _ = protocol.make_query(task, episodes, rewards)
        old_hits = active_matches(
            state, repair.digest(old_q), old_q["需审查的原正奖励"], variants
        )
        for i in positives:
            match = old_hits.get(positions[i])
            if match:
                rid = match[1]
                receipts[i] = ("cross", rid, state["rules"][rid]["author_group"])

    def replay(rid, supplement, stage):
        if use_native:
            verifier = native.prepare(task, supplement, episodes)
        elif not use_structured:
            executable = direct.compiled(supplement)
        hits = []
        failures = []
        for i in positives:
            if i in receipts:
                continue
            try:
                if use_structured:
                    rejected = structured.rejects(supplement, episodes[i])
                elif use_native:
                    rejected = native.rejects(verifier, episodes[i])
                else:
                    rejected = direct.rejects(executable, episodes[i], views[i])
            except Exception as exc:
                failures.append(
                    {
                        "phase": "execute",
                        "stage": stage,
                        "position": i + 1,
                        "session": ids[i],
                        "rule": rid,
                        "error": f"{type(exc).__name__}: {exc}"[:240],
                        "code_line": None if use_json else direct.failed_code_line(exc, supplement),
                    }
                )
                continue
            if rejected:
                hits.append(i)
        errors.extend(failures)
        return hits, failures

    rule_key = {"native": "verify", "structured": "check", "direct": "code"}[mode]
    for rid, rule in (() if local_only else rules.items()):
        try:
            hits, _ = replay(rid, rule[rule_key], "cross")
        except ValueError as exc:
            if not use_json:
                raise
            errors.append({"phase": "compile", "stage": "cross", "rule": rid, "error": str(exc)[:240]})
            continue
        for i in hits:
            receipts[i] = ("cross", rid, rule["author_group"])

    reason = "no_new_review"
    detail = ""
    if eligible and any(i not in receipts for i in positives):
        payload = q
        retries = 3 if use_json else 1
        for attempt in range(retries + 1):
            stage = f"{mode}_retry" if attempt else mode
            response = yield stage, payload
            logs.append({"stage": stage, "input": payload, **response})
            if "skipped" in response:
                reason, detail = response["skipped"], ""
                break
            try:
                raw = response.get("text", "")
                if use_structured:
                    supplement, detail, declared = structured.proposal(raw, task, episodes, positives)
                elif use_native:
                    supplement, detail = native.proposal(raw, q["verify"], episodes)
                else:
                    supplement, detail = direct.proposal(raw)
                if supplement is None:
                    reason = "model_declined"
                    break
                if local_only and supplement["kind"] not in ("field", "count"):
                    reason = "unsupported_training_rule"
                    break
                rid = repair.digest([task.id, mode, supplement])
                hits, failures = replay(rid, supplement, stage)
            except (TypeError, ValueError, SyntaxError) as exc:
                reason = "invalid_patch"
                if use_native and isinstance(exc, native.PreflightError):
                    failures = [{"phase": "compile", "error": f"ValueError: {issue}"} for issue in exc.issues]
                    detail = failures[0]["error"][:400]
                else:
                    detail = f"{type(exc).__name__}: {exc}"[:400]
                    failures = [{"phase": "compile", "error": detail}]
            else:
                if not failures:
                    if use_structured and hits and not declared.intersection(hits):
                        reason = "scope_mismatch"
                        detail = f"Reported positions {sorted(i + 1 for i in declared)}; replay would change {sorted(i + 1 for i in hits)}"
                        break
                    reason = "no_reward_change"
                    if hits:
                        if use_native:
                            rules.clear()
                        rules[rid] = {rule_key: supplement, "reason": detail, "author_group": key}
                        installed.append(rid)
                        state["version"] += 1
                        for i in hits:
                            receipts[i] = ("local", rid, key)
                        reason = f"{mode}_patch"
                    break
                reason, detail = "patch_execution_error", failures[0]["error"]
            if use_json:
                logs[-1]["validation_errors"] = failures
            if attempt < retries:
                payload = direct.retry_query(q, response, failures, full_group=use_json)
                if use_json:
                    payload["retry_attempt"] = attempt + 1
                    payload["max_retries"] = retries
    result = [0.0 if i in receipts else r for i, r in enumerate(rewards)]
    trace = [
        {"session": ids[i], "route": route, "rule": rid, "source_group": group}
        for i, (route, rid, group) in sorted(receipts.items())
    ]
    pointer = snapshot_pointer(root, task.id, state) if installed else EMPTY if local_only else req["patch"]
    atomic_json(
        root / "grounded/decisions" / (key + ".json"),
        {
            "task": task.id,
            "mode": requested_mode,
            "input_digest": repair.digest(q),
            "model_calls": logs,
            "receipts": trace,
            "witnessed": installed,
            "promoted": installed,
            "known_correct_variants": [],
            "reason": reason,
            "detail": detail,
            "execution_errors": errors,
            "state": pointer,
        },
    )
    return {
        "rewards": result,
        "patch": EMPTY if local_only else pointer,
        "flips": len(trace),
        "local_flips": sum(x["route"] == "local" for x in trace),
        "cross_flips": sum(x["route"] == "cross" for x in trace),
        "eligible": eligible,
        "queried": bool(logs) and "skipped" not in logs[0],
        "accepted": bool(installed),
        "reason": reason,
        "input_tokens": sum(x.get("input_tokens", 0) for x in logs),
        "output_tokens": sum(x.get("output_tokens", 0) for x in logs),
    }


def run_request(root, req):
    tid = req["task"]
    task = repair.task_from_id(tid)
    ids = req["ids"]
    rewards = req["raw"]
    key = group_key(ids)
    state = load_state(EMPTY if req.get("mode") == "structured-local" else req["patch"], tid)
    episodes = []
    for sid, r in zip(ids, rewards, strict=True):
        p = root / "evidence" / (sid + ".json.gz")
        if r not in (0, 1) or not p.exists():
            episodes.append(None)
            continue
        with gzip.open(p, "rt") as f:
            ev = json.load(f)
        if ev["task"] != tid or ev["raw_reward"] != r:
            raise ValueError("Mismatched real evidence " + sid)
        episodes.append(ev)
    if req.get("mode") in ("direct", "native", "structured", "structured-local"):
        return (yield from run_direct(root, req, task, key, state, episodes))

    q, variants, positions, correct = protocol.make_query(task, episodes, rewards)
    sig = repair.digest(q)
    present = q["需审查的原正奖励"]
    result = list(rewards)
    receipts = active_matches(state, sig, present, variants)
    logs = []
    candidates = []

    def request(stage, payload):
        response = yield (stage, payload)
        logs.append({"stage": stage, "input": payload, **response})
        return response.get("text", "")

    eligible = (
        len(ids) == 8
        and sum(r == 1 and ev is not None for r, ev in zip(rewards, episodes)) >= 2
    )
    if eligible:
        raw = yield from request("diagnose", q)
        rows, needs_format = protocol.rows_for(q, raw)
        if needs_format:
            done = {r[0] for r in rows}
            left = [v for v in present if v not in done]
            if left:
                raw2 = yield from request(
                    "format",
                    {
                        **q,
                        "需重排的V": left,
                        "上次输出": raw,
                        "重排请求": "仅复核所列旧正奖励。逐字摘录实际交付与题面，不能挪用原0的错误。",
                    },
                )
                rows += [r for r in protocol.rows_for(q, raw2)[0] if r[0] in left]
        for b, payload in protocol.proposals(q, rows):
            raw = yield from request("author", payload)
            rule, hits, error = assess(raw, b, q, variants)
            if error:
                raw = yield from request(
                    "retry",
                    {
                        **payload,
                        "上次代码": raw,
                        "实际执行错误": error,
                        "接口提醒": "delivery是单条交付列表，refs仅含所列S键。只返回被举证项的整数索引或None。",
                    },
                )
                rule, hits, error = assess(raw, b, q, variants)
            if not hits:
                continue
            rid = repair.digest([tid, rule])
            if all(v in receipts for v, _ in hits):
                continue
            if rid not in state["rules"]:
                state["rules"][rid] = {
                    **rule,
                    "status": "pending",
                    "origin": sig,
                    "author_group": key,
                    "used_controls": [],
                }
            candidates.append(rid)
            for v, idx in hits:
                receipts.setdefault(v, ("local", rid, idx))
    trace = []
    for i, (sid, v, r) in enumerate(zip(ids, positions, rewards, strict=True)):
        if r != 1 or v not in receipts:
            continue
        route, rid, idx = receipts[v]
        rule = state["rules"][rid]
        d = variants[v]["delivery"][rule["delivery"]]
        result[i] = 0.0
        trace.append(
            {
                "session": sid,
                "rule": rid,
                "source_group": rule["author_group"],
                "route": route,
                "clause": rule["clause"],
                "field": rule["delivery"],
                "actual": d[idx] if idx >= 0 else d,
                "reference": {n: variants[v]["refs"][n] for n in rule["refs"].values()},
            }
        )
    # Only new, independently confirmed *real* positives are validation controls.
    # A candidate cannot see a later group's labels before scoring that group.
    if correct:
        state["controls"][sig] = {v: variants[v] for v in sorted(correct)}
    promoted = []
    for rid, rule in state["rules"].items():
        if rule["status"] != "pending":
            continue
        distinct = False
        for other, controls in state["controls"].items():
            for v, obj in controls.items():
                _, st = evaluate(rule, obj)
                if st == "reject":
                    rule.update(status="veto", veto_control=[other, v])
                    break
                if st == "keep" and other != rule["origin"]:
                    distinct = True
            if rule["status"] == "veto":
                break
        if distinct and rule["status"] == "pending":
            rule.update(
                status="active",
                used_controls=sorted(state["controls"]),
                promoted_after=key,
            )
            state["version"] += 1
            promoted.append(rid)
    pointer = (
        snapshot_pointer(root, tid, state)
        if state["controls"] or state["rules"]
        else req["patch"]
    )
    atomic_json(
        root / "grounded/decisions" / (key + ".json"),
        {
            "task": tid,
            "input_digest": sig,
            "model_calls": logs,
            "receipts": trace,
            "witnessed": candidates,
            "promoted": promoted,
            "known_correct_variants": sorted(correct),
            "state": pointer,
        },
    )
    return {
        "rewards": result,
        "patch": pointer,
        "flips": len(trace),
        "local_flips": sum(x["route"] == "local" for x in trace),
        "cross_flips": sum(x["route"] == "cross" for x in trace),
        "eligible": eligible,
        "queried": bool(logs),
        "accepted": bool(promoted),
        "reason": "grounded_evidence",
        "input_tokens": sum(x.get("input_tokens", 0) for x in logs),
        "output_tokens": sum(x.get("output_tokens", 0) for x in logs),
    }


def review(first, outcomes, task, root, *, mode="grounded"):
    """Called with the training pipeline's existing exclusive per-task lock."""
    ids = [m["session_id"] for m in first]
    key = group_key(ids)
    journal = root / "groups" / (key + ".json")
    registry = root / "patches" / (task.id + ".json")
    local_only = mode == "structured-local"
    pointer = json.loads(registry.read_bytes()) if not local_only and registry.exists() else EMPTY
    if journal.exists():
        row = json.loads(journal.read_bytes())
    else:
        minimum = 1 if mode in ("direct", "native", "structured") and "grounded_snapshot" in pointer else 2
        if len(ids) == 8 and outcomes.count(1) >= minimum:
            req = {
                "grounded": True,
                "mode": mode,
                "task": task.id,
                "ids": ids,
                "raw": outcomes,
                "patch": pointer,
            }
            result = repair.request_model(root, key, req, timeout=3600)
            if "error" in result:
                raise RuntimeError("Frozen grounded worker failed: " + result["error"])
        else:
            result = dict(
                rewards=list(outcomes),
                patch=pointer,
                eligible=False,
                queried=False,
                accepted=False,
                reason="fewer_than_two_passes_or_wrong_size",
                flips=0,
                local_flips=0,
                cross_flips=0,
                input_tokens=0,
                output_tokens=0,
            )
        row = {
            "task_id": task.id,
            "group_id": first[0].get("group_id"),
            "session_ids": ids,
            "raw_rewards": outcomes,
            "previous_digest": pointer.get("digest"),
            **result,
        }
        atomic_json(journal, row)
    if not local_only and pointer.get("digest") == row["previous_digest"] and row["patch"] != pointer:
        atomic_json(registry, row["patch"])
    restored = dict(zip(row["session_ids"], row["rewards"], strict=True))
    return [restored[sid] for sid in ids], row
