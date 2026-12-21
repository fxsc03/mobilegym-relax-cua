"""Verifier repair over a real group and read-only episode evidence."""

import copy
import json
import re
import traceback
from functools import lru_cache

from bench_env.task.judge import StateComparator
from mobilegym_agent import repair

from . import engine, evidence
from .runtime import ReadMap, run_checked


def episode_view(task, episode, *, include_deliveries=False):
    diffs = StateComparator.diff_states(episode["before"], episode["after"])
    changes = [
        {"path": d["path"], "before": d["init"], "after": d["curr"]}
        for d in sorted(diffs, key=lambda d: (d["path"], repair.canonical(d)))
        if "._temp." not in d["path"]
        and d["path"].rsplit(".", 1)[-1] not in repair.VOLATILE
    ]
    refs = {}
    if re.search("查|看|读|找|搜索", task.description):
        try:
            refs = evidence.packet(task, episode)["S"]
        except (LookupError, TypeError, ValueError, StopIteration, OSError):
            pass
        if not refs:
            # Original records supply facts that remain unchanged during a query.
            initial = {**episode, "after": episode["before"]}
            refs = dict(evidence.source_view(initial, task)["relevant_records"][:4])
    view = {}
    if include_deliveries:
        try:
            deliveries = evidence.project(task, episode)["destination"]
        except (LookupError, TypeError, ValueError):
            deliveries = {}
        if deliveries:
            view["deliveries"] = deliveries
        try:
            products = evidence.ebay_result_products(episode)
        except (OSError, TypeError, ValueError):
            products = []
        if products:
            refs["ebay.catalog_of_search_results"] = products
    return {**view, "changes": changes, "query_facts": refs}


def make_query(task, views, rewards, rules, *, only_positives=False):
    seen = {}
    diffs = []
    for i, view in enumerate(views, 1):
        if only_positives and (rewards[i - 1] != 1 or view is None):
            continue
        if view is None:
            diffs.append(None)
            continue
        key = repair.digest(view)
        evidence_view = {"same_as": seen[key]} if key in seen else view
        if only_positives:
            evidence_view = {"position": i, "reward": rewards[i - 1], **evidence_view}
        diffs.append(evidence_view)
        seen.setdefault(key, i)
    verifier = task.record["verify"]
    if rules:
        verifier = {**verifier, "active_patches": [r["code"] for r in rules.values()]}
    if only_positives:
        return {"task": task.description, "env_diff": diffs, "verify": verifier}
    return {
        "task": task.description,
        "verify": verifier,
        "reward": rewards,
        "env_diff": diffs,
    }


def retry_query(query, response, failures, *, full_group=False):
    grouped = {}
    for failure in failures:
        key = (failure["phase"], failure["error"], failure.get("code_line"))
        positions = grouped.setdefault(key, [])
        if "position" in failure:
            positions.append(failure["position"])
    feedback = {
        "patch_errors": [
            {
                "phase": phase,
                "error": error,
                "positions": positions,
                **({"code_line": line} if line else {}),
            }
            for (phase, error, line), positions in grouped.items()
        ],
        "previous_response": response.get("text", ""),
        "reached_output_limit": response.get("output_tokens", 0)
        >= response.get("max_new_tokens", 680),
    }
    if full_group or failures[0]["phase"] == "compile":
        return {**query, **feedback}

    examples = {}
    for positions in grouped.values():
        position = positions[0]
        view = query["env_diff"][position - 1]
        if "same_as" in view:
            view = query["env_diff"][view["same_as"] - 1]
        examples[position] = view
    return {
        **feedback,
        "task": query["task"],
        "verify": query["verify"],
        "reward": query["reward"],
        "failing_env_examples": examples,
    }


def failed_code_line(exc, code):
    lines = code.splitlines()
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        if frame.filename == "<frozen_9b_patch>":
            index = frame.lineno - 2  # The sandbox adds one function header.
            if 0 <= index < len(lines):
                return lines[index].strip()[:240]
    return None


def proposal(raw):
    message = raw.strip()
    if message.startswith(("不能改", "无法修改")):
        return None, message[:400]
    if not message:
        raise ValueError("Empty verifier response")
    # Retain compatibility with responses from the earlier JSON wrapper.
    if not message.lstrip(chr(96)).startswith(("{", "json")):
        return engine.extract(message, argument_factory="episode"), ""
    data = json.loads(message.strip(chr(96)).removeprefix("json").strip())
    if not isinstance(data, dict) or "patch" not in data:
        raise ValueError("Expected a patch object")
    code = data["patch"]
    if code is not None and (not isinstance(code, str) or not code.strip()):
        raise ValueError("Expected a Python body or null")
    return (
        engine.extract(code, argument_factory="episode") if code is not None else None,
        str(data.get("reason", ""))[:400],
    )


@lru_cache(maxsize=256)
def compiled(code):
    return engine.compile_patch(code, extra_calls=("diff", "facts", "episode"))


def rejects(code, episode, view):
    read = False
    access = {"missing": False, "sources": set()}

    def observe(value):
        nonlocal read
        read = True
        return copy.deepcopy(value)

    initial = episode["before"]
    final = episode["after"]
    result = run_checked(
        code,
        {
            "before": lambda path, default=None: observe(
                engine.lookup(initial["apps"], path, default)
            ),
            "get": lambda path, default=None: observe(
                engine.lookup(final["apps"], path, default)
            ),
            "new": lambda path: observe(engine.added(episode, path)),
            "msgs": lambda contact: observe(engine.texts(episode, contact)),
            "diff": lambda: observe(view["changes"]),
            "facts": lambda: observe(view["query_facts"]),
            "episode": lambda: ReadMap(
                {
                    "diff": view["changes"],
                    "changes": view["changes"],
                    "facts": view["query_facts"],
                },
                access,
                root=True,
            ),
        },
    )
    if result is not None and type(result) is not bool:
        raise ValueError("Verifier must return False, True, or None")
    if access["missing"]:
        return False
    if result is False and not (read or access["sources"]):
        raise ValueError("Verifier rejected without reading the environment")
    return result is False
