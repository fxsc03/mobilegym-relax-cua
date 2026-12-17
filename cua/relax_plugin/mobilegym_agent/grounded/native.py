"""Append JSON checks understood by the original OM2RL verifier."""

import copy
import json
import re

from bench_env.task.workflows.verifier_v1 import _resolve
from mobilegym_agent import repair
from om2rl import make_task

from .runtime import execution_deadline


OPS = {
    "eq", "contains", "not_contains", "absent", "changed", "approx",
    "nonempty", "length_at_least", "new_contains", "new_contains_any",
    "new_contains_exactly_once", "new_contains_regex", "new_linked",
    "references_new", "any_of",
}
EXTRA_TYPES = {
    "wechat": {"contact": str, "contains": list, "not_contains": list},
    "notes": {"title": str, "contains": list, "not_contains": list},
    "calendar": {"title": str, "all_day": bool, "reminder": int},
    "kapi": {
        "type_": str, "category_name": str, "amount": (int, float),
        "note_contains": str, "date_ymd": list,
    },
}
TEXT_LISTS = {"contains", "not_contains"}


class PreflightError(ValueError):
    def __init__(self, issues):
        self.issues = tuple(dict.fromkeys(issues))
        super().__init__("\n".join(self.issues))


def assertion_errors(check, location):
    if not isinstance(check, dict) or not isinstance(check.get("op"), str) or check["op"] not in OPS:
        yield f"{location}: Expected an assertion with a supported native op"
        return
    op = check["op"]
    if op == "any_of":
        branches = check.get("expected") or check.get("assertions")
        if not isinstance(branches, list) or not branches:
            yield f"{location}: any_of requires a nonempty list of assertions"
            return
        for index, child in enumerate(branches):
            yield from assertion_errors(child, f"{location}.any_of[{index}]")
        return
    source, path = check.get("source", "apps"), check.get("path", "")
    if source not in ("apps", "os", "route", "answer") or not isinstance(path, str):
        yield f"{location}: Expected a native assertion source and path"
    elif source != "answer" and path.startswith(source + "."):
        yield f"{location}: Path must be relative to source {source}: {path!r}"
    if op not in ("absent", "changed", "nonempty") and "expected" not in check:
        yield f"{location}: {op} requires expected"
        return
    want = check.get("expected")
    if op == "new_contains_regex":
        if not isinstance(want, dict) or not isinstance(want.get("match"), dict):
            yield f"{location}: new_contains_regex requires expected.match"
        elif not isinstance(want.get("field"), str) or not isinstance(want.get("pattern"), str):
            yield f"{location}: new_contains_regex requires a field and pattern"
        else:
            try:
                re.compile(want["pattern"])
            except re.error as exc:
                yield f"{location}: Invalid regular expression: {exc}"
    if op == "new_contains_any" and (not isinstance(want, list) or not want):
        yield f"{location}: new_contains_any requires a list of alternatives"


def merge(verify, patch, episodes):
    issues = []
    if set(patch) - {"assertions", "extra_checks", "reason"}:
        issues.append("Return additional assertions and/or extra_checks")
    assertions = patch.get("assertions", [])
    extras = patch.get("extra_checks", {})
    if not isinstance(assertions, list):
        issues.append("assertions must be a list")
        assertions = []
    if not isinstance(extras, dict):
        issues.append("extra_checks must be an object")
        extras = {}

    result = copy.deepcopy(verify)
    for index, assertion in enumerate(assertions):
        problems = list(assertion_errors(assertion, f"assertions[{index}]"))
        issues.extend(problems)
        if not problems and assertion not in result["assertions"]:
            result["assertions"].append(assertion)

    if extras:
        merged = result.get("extra_checks") or {}
        for app, checks in extras.items():
            if app not in EXTRA_TYPES or not isinstance(checks, dict) or not checks:
                issues.append(f"Unsupported extra_checks for {app}")
                continue
            current = merged.setdefault(app, {})
            for key, value in checks.items():
                allowed = EXTRA_TYPES[app].get(key)
                if allowed is None or not isinstance(value, allowed):
                    issues.append(f"Unsupported extra_checks.{app}.{key} or wrong type")
                elif key in TEXT_LISTS:
                    if any(not isinstance(item, str) or not item for item in value):
                        issues.append(f"Expected nonempty strings for extra_checks.{app}.{key}")
                    elif value:
                        current[key] = list(dict.fromkeys([*(current.get(key) or []), *value]))
                elif key == "date_ymd" and (len(value) != 3 or any(type(part) is not int for part in value)):
                    issues.append("extra_checks.kapi.date_ymd requires [year, month, day]")
                elif key in current and current[key] != value:
                    issues.append(f"Keep the existing extra_checks.{app}.{key} value")
                else:
                    current[key] = value
            target = {"wechat": "contact", "notes": "title", "calendar": "title"}.get(app)
            if target and not current.get(target):
                issues.append(f"extra_checks.{app} requires {target}")
            if set(current.get("contains") or []) & set(current.get("not_contains") or []):
                issues.append(f"Conflicting text conditions in extra_checks.{app}")
        result["extra_checks"] = merged
    if issues:
        checks, apps = additions(verify, result)
        issues.extend(evidence_errors(checks, apps, episodes))
        raise PreflightError(issues)
    return result


def proposal(raw, verify, episodes):
    message = raw.strip()
    if message.startswith(("不能改", "无法修改")):
        return None, message[:400]
    patch = json.loads(message.strip(chr(96)).removeprefix("json").strip())
    if not isinstance(patch, dict):
        raise ValueError("Expected a verifier JSON object")
    detail = str(patch.get("reason", ""))[:400]
    if patch.get("abstain") is True:
        return None, detail
    return merge(verify, patch, episodes), detail


def has_collection(episode, source, path):
    initial = _resolve(episode["before"].get(source), path)
    final = _resolve(episode["after"].get(source), path)
    return isinstance(initial, (list, dict)) and type(initial) is type(final)


def new_match_errors(assertion, episodes):
    op = assertion["op"]
    if op == "any_of":
        for option in assertion.get("expected") or assertion["assertions"]:
            yield from new_match_errors(option, episodes)
        return
    if op not in ("new_contains", "new_contains_any", "new_contains_exactly_once"):
        return

    expected = assertion["expected"]
    options = expected if op == "new_contains_any" else [expected]
    if all(isinstance(item, dict) for item in options):
        return
    source, path = assertion.get("source", "apps"), assertion.get("path", "")
    row_types = set()
    for episode in episodes:
        for side in ("before", "after"):
            collection = _resolve(episode[side].get(source), path)
            if isinstance(collection, dict):
                collection = collection.values()
            elif not isinstance(collection, list):
                continue
            row_types.update(type(row) for row in collection)
    if row_types != {dict}:
        return
    if op == "new_contains_any":
        yield f"{op} at {path} requires each expected alternative to be an object matching record fields"
    else:
        yield f"{op} at {path} requires an expected object matching record fields, got {type(expected).__name__}"


def has_path(root, path):
    if _resolve(root, path) is not None:
        return True
    parent, _, leaf = path.rpartition(".")
    container = _resolve(root, parent)
    return isinstance(container, dict) and leaf in container


def has_evidence(assertion, episodes):
    op = assertion["op"]
    if op == "any_of":
        return any(
            has_evidence(child, episodes)
            for child in assertion.get("expected") or assertion["assertions"]
        )
    source, path = assertion.get("source", "apps"), assertion.get("path", "")
    if op.startswith("new_"):
        return any(has_collection(ep, source, path) for ep in episodes)
    if source == "answer" or op == "absent" or (op == "eq" and assertion["expected"] is None):
        return True
    return any(
        has_path(ep[side].get(source), path)
        for ep in episodes for side in ("before", "after")
    )


def additions(original, verify):
    checks = [a for a in verify["assertions"] if a not in original["assertions"]]
    extra = original.get("extra_checks") or {}
    apps = [app for app, spec in (verify.get("extra_checks") or {}).items() if extra.get(app) != spec]
    return checks, apps


def evidence_errors(checks, apps, episodes):
    real = [ep for ep in episodes if ep is not None]
    for assertion in checks:
        if not has_evidence(assertion, real):
            name = assertion.get("path") or assertion.get("field") or assertion["op"]
            yield f"Native assertion paths are unresolved in the saved group: {name}"
        yield from new_match_errors(assertion, real)
    for app in apps:
        if not any(app in ep["after"]["apps"] for ep in real):
            yield f"No app evidence for extra_checks.{app}"


def prepare(task, verify, episodes):
    checks, apps = additions(task.record["verify"], verify)
    issues = list(evidence_errors(checks, apps, episodes))
    if issues:
        raise PreflightError(issues)
    return task, make_task({**task.record, "verify": verify}), checks, apps


def rejects(prepared, episode):
    original, patched, checks, apps = prepared
    if any(not has_evidence(assertion, (episode,)) for assertion in checks):
        return False
    if any(app not in episode["after"]["apps"] for app in apps):
        return False
    with execution_deadline():
        result = repair.judge_episode(episode, patched)
        if result.judge_error:
            raise ValueError(result.judge_error)
        if result.success:
            return False
        return repair.baseline(episode, original)
