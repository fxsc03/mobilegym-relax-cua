"""Compile evidence-backed proposals into read-only checks on saved app state."""

import json
import re

from bench_env.task.workflows.verifier_v1 import _resolve

IDENTIFIERS = ("id", "contentId", "productId", "uid", "key")
PATH = re.compile(r"[^.\[\]]+(?:\.[^.\[\]]+)+")


def _scalar(value):
    return isinstance(value, str) or type(value) in (int, float, bool)


def _rows(state, path):
    return _resolve(state["apps"], path)


def _matches(row, predicate):
    return not predicate or isinstance(row, dict) and all(
        key in row and type(row[key]) is type(value) and row[key] == value
        for key, value in predicate.items()
    )


def _indexed(before, after):
    if isinstance(before, dict) and isinstance(after, dict):
        if all(isinstance(row, dict) for row in (*before.values(), *after.values())):
            return before, after
    if not isinstance(before, list) or not isinstance(after, list):
        return None
    rows = before + after
    if all(type(row) in (str, int) for row in rows):
        if len(set(before)) == len(before) and len(set(after)) == len(after):
            return {row: row for row in before}, {row: row for row in after}
    if not rows or not all(isinstance(row, dict) for row in rows):
        return None
    for field in IDENTIFIERS:
        if all(type(row.get(field)) in (str, int) for row in rows):
            old = {row[field]: row for row in before}
            new = {row[field]: row for row in after}
            if len(old) == len(before) and len(new) == len(after):
                return old, new
    return None


def _difference(indexed):
    old, new = indexed
    added = [row for key, row in new.items() if key not in old]
    removed = {key: row for key, row in old.items() if key not in new}
    return added, removed


def _incidental_history(path):
    parts = path.lower().replace("_", "").split(".")
    return parts[-1] in ("searchhistory", "watchhistory", "playbackhistory") or (
        parts[-1] == "history" and any(part.startswith("search") for part in parts[:-1])
    )


def collection_changes(episode, changes):
    """Expose actual added and removed identities without any task answer labels."""
    paths = dict.fromkeys(
        change["path"].removeprefix("apps.").split("[", 1)[0]
        for change in changes if change["path"].startswith("apps.")
    )
    summaries = {}
    for path in paths:
        if _incidental_history(path):
            continue
        indexed = _indexed(_rows(episode["before"], path), _rows(episode["after"], path))
        if indexed is None:
            continue
        added, removed = _difference(indexed)
        if added or removed:
            summaries[path] = {"added_count": len(added), "removed_ids": list(removed)[:16]}
    return summaries


def group_changes(episodes, views, rewards):
    paths = dict.fromkeys(
        path for view, reward in zip(views, rewards, strict=True) if view and reward == 1
        for path in view["collections"]
    )
    group = {}
    for path in paths:
        added_counts, removals, quantities = {}, {}, {}
        for position, (episode, reward) in enumerate(zip(episodes, rewards, strict=True), 1):
            if episode is None or reward != 1:
                continue
            before, after = (_rows(episode[side], path) for side in ("before", "after"))
            indexed = _indexed(before, after)
            if indexed is not None:
                added, removed = _difference(indexed)
                added_counts[position] = len(added)
                if removed:
                    removals[position] = list(removed)[:16]
            if isinstance(before, list) and isinstance(after, list):
                for row in before + after:
                    if not isinstance(row, dict) or type(row.get("quantity")) is not int:
                        continue
                    field = next((key for key in ("productId", "id") if isinstance(row.get(key), str)), None)
                    if field is None:
                        continue
                    key = field, row[field]
                    spec = {"kind": "count", "path": path, "match": dict([key]), "quantity_field": "quantity"}
                    delta = observed(spec, episode)
                    if delta:
                        quantities.setdefault(key, {})[position] = delta
        group[path] = {
            "added_by_position": added_counts,
            **({"removed_ids_by_position": removals} if removals else {}),
            **({"quantity_changes": [
                {"match": dict([key]), "quantity_field": "quantity", "delta_by_position": delta}
                for key, delta in quantities.items()
            ]} if quantities else {}),
        }
    return group


def observed(check, episode):
    before = _rows(episode["before"], check["path"])
    after = _rows(episode["after"], check["path"])
    predicate = check.get("match", {})
    quantity = check.get("quantity_field")
    if quantity:
        amounts = []
        for rows in (before, after):
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                return None
            values = [row.get(quantity) for row in rows if _matches(row, predicate)]
            if any(type(value) is not int or value < 0 for value in values):
                return None
            amounts.append(sum(values))
        return amounts[1] - amounts[0]

    indexed = _indexed(before, after)
    if indexed is None:
        return None
    added, removed = _difference(indexed)
    if check["kind"] == "preserve":
        allowed = check["allowed_removals"]
        return sorted(str(key) for key, row in removed.items() if not any(
            _matches(row, item) if isinstance(item, dict) else row == item for item in allowed
        ))
    selected = [row for row in added if _matches(row, predicate)]
    if check["kind"] == "count":
        return len(selected)
    if len(selected) == 1 and isinstance(selected[0], dict):
        value = selected[0].get(check["field"])
        return value if _scalar(value) else None
    return None


def _violates(check, actual):
    if actual is None:
        return False
    if check["kind"] == "preserve":
        return bool(actual)
    if check["kind"] == "count":
        expected = check["expected"]
        return actual > expected or "quantity_field" in check and actual < expected
    expected = check["expected"]
    return type(actual) is not type(expected) or actual != expected


def rejects(check, episode):
    return _violates(check, observed(check, episode))


def _quantity_target(verify, path, episodes, positions):
    # A single explicitly targeted entity in the original verifier can already
    # identify the quantity to measure. Reuse it across all real trajectories.
    matches = [
        item["expected"] for item in verify.get("assertions", [])
        if item.get("source", "apps") == "apps" and item.get("path") == path
        and item.get("op") == "contains" and isinstance(item.get("expected"), dict)
        and item["expected"] and all(_scalar(value) for value in item["expected"].values())
    ]
    if len(matches) == 1:
        spec = {"kind": "count", "path": path, "match": matches[0], "quantity_field": "quantity"}
        if any(observed(spec, episodes[i]) not in (None, 0) for i in positions):
            return spec
    return {}


def proposal(raw, task, episodes, positives):
    data = json.loads(raw.strip().strip("`").removeprefix("json").strip())
    if not isinstance(data, dict):
        raise ValueError("Output must be a JSON object")
    reason = str(data.get("reason", ""))[:400]
    if data.get("abstain") is True:
        return None, reason, set()
    kind, path, quote = (data.get(field) for field in ("kind", "path", "quote"))
    if kind not in ("field", "count", "preserve"):
        raise ValueError("kind must be field, count, or preserve")
    if not isinstance(path, str) or not PATH.fullmatch(path.removeprefix("apps.")):
        raise ValueError("path must be a plain collection path with no indexes")
    path = path.removeprefix("apps.")
    if not isinstance(quote, str) or not quote.strip() or "".join(quote.split()) not in "".join(task.description.split()):
        raise ValueError("quote must be an exact excerpt from the task")
    check = {"kind": kind, "path": path}
    verify = task.record["verify"]
    positions = data.get("positions")
    if not isinstance(positions, list) or not positions or not all(type(i) is int for i in positions):
        raise ValueError("positions must be a list of original-positive trajectory numbers")
    declared = {i - 1 for i in positions} & set(positives)
    if not declared:
        raise ValueError("None of the reported positions has an original positive with saved evidence")

    if kind == "preserve":
        check["allowed_removals"] = [
            item["expected"] for item in verify.get("assertions", [])
            if item.get("source", "apps") == "apps" and item.get("path") == path
            and item.get("op") == "not_contains" and item.get("expected")
        ]
        if not check["allowed_removals"]:
            raise ValueError("preserve needs the original verifier to identify the authorized removal")
    elif kind == "field":
        field = data.get("field")
        if not isinstance(field, str) or not field:
            raise ValueError("field must name a property on the new record")
        predicate = data.get("match")
        expected = data.get("expected")
        if isinstance(predicate, str) and expected in (None, predicate):
            expected, predicate = predicate, None
        predicate = {} if predicate is None else predicate
        if not isinstance(predicate, dict) or not all(_scalar(value) for value in predicate.values()):
            raise ValueError("match must be an object of record fields and scalar values")
        if field in predicate:
            raise ValueError("match must locate the record independently of the checked field")
        if not isinstance(expected, str) or not expected.strip() or expected not in task.description or expected not in quote:
            raise ValueError("For field checks, expected must be the literal text in quote")
        check.update(field=field, expected=expected)
        if predicate:
            check["match"] = predicate
    else:
        expected = data.get("expected")
        if type(expected) is not int or expected < 0:
            raise ValueError("count requires a nonnegative integer expected value")
        check["expected"] = expected
        changed = verify.get("expected_changes", [])
        path_in_goal = any(
            item == f"apps.{path}" or item.startswith(f"apps.{path}.")
            or f"apps.{path}".startswith(item + ".") for item in changed
        )
        if _incidental_history(path) and not path_in_goal:
            raise ValueError("Search and playback history changes alone are not business violations")
        if expected == 0 and (not changed or path_in_goal):
            raise ValueError("A zero limit is only permitted on a separate collection; use preserve for deletions")
        quantity = data.get("quantity_field")
        if quantity is None and expected:
            check.update(_quantity_target(verify, path, episodes, declared))
        elif quantity is not None:
            predicate = data.get("match")
            if (not isinstance(quantity, str) or not quantity or not expected or not isinstance(predicate, dict)
                    or not predicate or not all(_scalar(value) for value in predicate.values())):
                raise ValueError("quantity_field requires a target match and a positive expected count")
            check.update(quantity_field=quantity, match=predicate)

    if all(observed(check, episodes[i]) is None for i in declared):
        raise ValueError("Cannot read the proposed check value from any reported trajectory")
    return check, reason, declared
