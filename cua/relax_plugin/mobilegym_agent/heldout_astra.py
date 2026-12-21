"""Score the approved Astra holdout on the same states as the live MobileGym judge."""

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path


VERSION = "b8671a32bc860cb06e0ab39b459402b17c8a925903dc8f5d3454b232e7c18585"
BUNDLE_NAME = "heldout-astra-verifiers.jsonl"
METRIC = "heldout_pass_rate_astra"


def _versions(data, task_ids):
    if hashlib.sha256(data).hexdigest() != VERSION:
        raise ValueError("Unexpected Astra verifier bundle checksum")
    rows = {"om2rl." + row["task_id"]: row for row in map(json.loads, data.splitlines())}
    if len(task_ids) != len(rows) or set(task_ids) != rows.keys():
        raise ValueError("Astra verifier IDs differ from the evaluation split")
    return rows


def install_bundle(source, run_dir, task_ids):
    data = Path(source).read_bytes()
    _versions(data, task_ids)
    path = run_dir / BUNDLE_NAME
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    staged.write_bytes(data)
    staged.replace(path)


def state_path(run_dir, session_id):
    return run_dir / "metrics" / "heldout-states" / f"{session_id}.json.gz"


def write_state(path, encoded):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(f".{os.getpid()}.tmp")
    staged.write_bytes(base64.b64decode(encoded, validate=True))
    staged.replace(path)


def _with_outbox(ev):
    """Project new outgoing WeChat text messages for the bundle's wechat-outbox-v1 rules."""
    before, after = ev["before"], ev["after"]
    old = before["apps"]["wechat"]
    new = after["apps"]["wechat"]
    me = new["user"]["wxid"]
    existing = {chat["id"]: {m["id"] for m in chat.get("messages", [])} for chat in old["chats"]}
    outbox = []
    for chat in new["chats"]:
        seen = existing.get(chat["id"], set())
        for message in chat.get("messages", []):
            if message["id"] not in seen and message.get("senderId") == me and message.get("type") == "text":
                outbox.append({"id": chat["id"], "content": message["content"]})
    return {**ev, "before": {**before, "apps": {**before["apps"], "outbox": []}},
            "after": {**after, "apps": {**after["apps"], "outbox": outbox}}}


def score_state(ev, version, task_id, original_reward):
    from mobilegym_agent.repair import judge_episode
    from om2rl import make_task, task_from_id

    task = task_from_id(task_id)
    if ev["task"] != task_id or task.record["verify"] != version["original"]["verify"]:
        raise ValueError(f"Unexpected state or original verifier for {task_id}")
    original = judge_episode(ev, task)
    if original.judge_error or int(original.success) != original_reward or ev["raw_reward"] != original_reward:
        raise ValueError(f"Original state replay differs from the live score for {task_id}")
    if not version["oracle_eligible"]:
        return None
    verify = version["candidate"]["verify"]
    if verify.get("oracle_input_version") == "wechat-outbox-v1":
        ev = _with_outbox(ev)
    result = judge_episode(ev, make_task({**task.record, "verify": verify}))
    if result.judge_error:
        raise ValueError(f"Astra judge error for {task_id}: {result.judge_error}")
    return int(result.success)


def compare(run_dir, task_ids, payload, samples_per_task):
    """Missing episodes and environment errors use the original fixed-denominator convention."""
    versions = _versions((run_dir / BUNDLE_NAME).read_bytes(), task_ids)
    deferred = sorted(tid for tid, v in versions.items() if not v["oracle_eligible"])
    total = len(task_ids) * samples_per_task
    paired = (len(task_ids) - len(deferred)) * samples_per_task
    original_paired = astra_paired = fallback_passed = 0
    episodes, errors = [], []
    for sample, reward in zip(payload["samples"], payload["rewards"], strict=True):
        meta = sample.metadata
        tid, sid = meta["task_id"], meta.get("session_id")
        eligible = versions[tid]["oracle_eligible"]
        row = {"task_id": tid, "session_id": sid, "original": None, "astra": None}
        episodes.append(row)
        if meta.get("env_error") or reward is None:
            row["status"] = "env_error"
            continue
        row["original"] = int(reward)
        if eligible:
            original_paired += int(reward)
        else:
            fallback_passed += int(reward)
        try:
            if not sid:
                raise ValueError("Missing evaluation session ID")
            with gzip.open(state_path(run_dir, sid), "rt", encoding="utf-8") as stream:
                candidate = score_state(json.load(stream), versions[tid], tid, reward)
        except Exception as exc:
            row["status"] = "scoring_error"
            row["error"] = f"{type(exc).__name__}: {exc}"
            errors.append({"task_id": tid, "session_id": sid, "error": row["error"]})
            continue
        row.update(astra=candidate, status="scored" if eligible else "original_fallback")
        if eligible:
            astra_paired += candidate
    result = {
        "version": VERSION, "denominator": total, "paired_denominator": paired, "deferred": deferred,
        "original_passed": original_paired + fallback_passed, "original_paired_passed": original_paired,
        "original_paired_pass_rate": original_paired / paired, "fallback_passed": fallback_passed,
        "episodes": episodes, "missing": total - len(episodes), "scoring_errors": errors,
    }
    if not errors:
        result.update(astra_paired_passed=astra_paired, astra_paired_pass_rate=astra_paired / paired,
                      astra_passed_with_fallback=astra_paired + fallback_passed,
                      astra_pass_rate_with_fallback=(astra_paired + fallback_passed) / total)
    return result
