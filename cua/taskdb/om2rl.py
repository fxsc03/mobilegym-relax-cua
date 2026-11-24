"""OpenMobile-Data-v2 RL tasks (``RL/task.jsonl``) as bench_env tasks with a declarative verifier.

Each record carries ``task`` (instruction, apps, max_steps, ...), ``init`` (simulated_time, empty
setup_profiles / prepare_state for all 2,475 records, ``assertion_initials``) and ``verify``
(``assertions``, ``expected_changes``, ``extra_checks``). See docs/rl_task_format.md.

* init  = bench_env ``BaseTask.setup``: reset the task apps to their default data, open/warm them,
          go home; the page is loaded under the record's frozen clock (``simulated_time`` URL param).
* verify = ``BaseTask.evaluate``: goal checks + side-effect report against ``expected_changes``.
          Goal checks = every assertion through MobileGym++'s own op executor
          (``bench_env/task/workflows/verifier_v1.py:_assertion_check``) + the ``extra_checks``
          executor below (MobileGym++ has none for this dict format). ``initial`` for the ``new_*``
          and ``changed`` ops is the live initial state, not ``assertion_initials``: the latter were
          recorded against an older default-data snapshot (relative timestamps, other kapi bills).

    task = make_task(load_records(path)["rl_0001"])     # task.id == "om2rl.rl_0001"
    obs0 = await task.setup(env)            # env URL from env_url_for(record, base_url)
    ...
    judge = task.evaluate(JudgeInput(init_obs=obs0_with_state, last_obs=final_obs_with_state))
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from bench_env.task.base import BaseTask
from bench_env.task.clocked.time_control import simulated_time_bootstrap_url
from bench_env.task.judge import JudgeInput
from bench_env.task.workflows.verifier_v1 import _assertion_check, _new_rows, _resolve

SUITE = "om2rl"
DEFAULT_RL_PATH = os.environ.get(
    "MOBILEGYM_RL_TASK_FILE", str(Path(__file__).resolve().parents[1] / "OpenMobile-Data-v2/RL/task.jsonl")
)
DEVICE_TZ = ZoneInfo("Asia/Shanghai")


@lru_cache(maxsize=4)
def load_records(path: str = DEFAULT_RL_PATH) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["task_id"]] = record
    return records


def env_url_for(record: dict[str, Any], base_url: str) -> str:
    return simulated_time_bootstrap_url(base_url, record["init"]["simulated_time"])


# --------------------------------------------------------------------------- extra_checks


def _text_ok(text: str, contains: list[str], not_contains: list[str]) -> bool:
    folded = text.casefold()
    return all(str(item).casefold() in folded for item in contains) and not any(
        str(item).casefold() in folded for item in not_contains
    )


def _new_items(input: JudgeInput, path: str) -> list[Any]:
    rows = _new_rows(_resolve(input.apps, path), _resolve(input.apps_init, path))
    return rows or []


def _check_notes(spec: dict[str, Any], input: JudgeInput) -> tuple[bool, Any]:
    """A note created during the task with this title whose body has/lacks the given text."""

    title = str(spec.get("title") or "").strip()
    matches = [
        note
        for note in _new_items(input, "notes.notes")
        if isinstance(note, dict) and str(note.get("title") or "").strip() == title
    ]
    passed = any(
        _text_ok(str(note.get("content") or ""), spec.get("contains") or [], spec.get("not_contains") or [])
        for note in matches
    )
    return passed, [note.get("content") for note in matches]


def _check_wechat(spec: dict[str, Any], input: JudgeInput) -> tuple[bool, Any]:
    """Messages the user sent to ``contact`` during the task, taken together, have/lack the text."""

    contact = str(spec.get("contact") or "").strip()
    me = _resolve(input.apps, "wechat.user.wxid")
    init_chats = {chat.get("id"): chat for chat in (_resolve(input.apps_init, "wechat.chats") or []) if isinstance(chat, dict)}
    sent: list[str] = []
    for chat in _resolve(input.apps, "wechat.chats") or []:
        if not isinstance(chat, dict):
            continue
        user = chat.get("user") or {}
        if contact not in {str(user.get("name") or "").strip(), str(user.get("wxid") or "").strip(), str(chat.get("id") or "")}:
            continue
        before = {message.get("id") for message in (init_chats.get(chat.get("id")) or {}).get("messages") or []}
        sent.extend(
            str(message.get("content") or "")
            for message in chat.get("messages") or []
            if isinstance(message, dict)
            and message.get("id") not in before
            and message.get("type") != "time"
            and (message.get("senderId") == me if me else message.get("senderId") != user.get("wxid"))
        )
    passed = bool(sent) and _text_ok("\n".join(sent), spec.get("contains") or [], spec.get("not_contains") or [])
    return passed, sent


def _check_calendar(spec: dict[str, Any], input: JudgeInput) -> tuple[bool, Any]:
    title = str(spec.get("title") or "").strip()
    events = [
        event
        for event in _new_items(input, "calendar.events")
        if isinstance(event, dict) and str(event.get("title") or "").strip() == title
    ]
    passed = any(
        ("all_day" not in spec or bool(event.get("allDay")) == bool(spec["all_day"]))
        and ("reminder" not in spec or event.get("reminderMinutesBefore") == spec["reminder"])
        for event in events
    )
    return passed, [{key: event.get(key) for key in ("title", "allDay", "reminderMinutesBefore")} for event in events]


def _check_kapi(spec: dict[str, Any], input: JudgeInput) -> tuple[bool, Any]:
    def ok(bill: dict[str, Any]) -> bool:
        if "type_" in spec and bill.get("type") != spec["type_"]:
            return False
        if "category_name" in spec and bill.get("categoryName") != spec["category_name"]:
            return False
        if "amount" in spec:
            amount = bill.get("amount")
            if not isinstance(amount, (int, float)) or abs(float(amount) - float(spec["amount"])) > 1e-6:
                return False
        if spec.get("note_contains") and str(spec["note_contains"]).casefold() not in str(bill.get("note") or "").casefold():
            return False
        if "date_ymd" in spec:
            stamp = bill.get("date")
            if not isinstance(stamp, (int, float)):
                return False
            day = datetime.fromtimestamp(stamp / 1000, tz=DEVICE_TZ)
            if [day.year, day.month, day.day] != list(spec["date_ymd"]):
                return False
        return True

    bills = [bill for bill in _new_items(input, "kapi.bills") if isinstance(bill, dict)]
    return any(ok(bill) for bill in bills), [
        {key: bill.get(key) for key in ("type", "categoryName", "amount", "note", "date")} for bill in bills
    ]


EXTRA_CHECKS = {"notes": _check_notes, "wechat": _check_wechat, "calendar": _check_calendar, "kapi": _check_kapi}


def run_extra_checks(extra: dict[str, Any] | None, input: JudgeInput) -> list[dict[str, Any]]:
    checks = []
    for app, spec in (extra or {}).items():
        runner = EXTRA_CHECKS.get(app)
        if runner is None:
            raise ValueError(f"unsupported extra_checks app: {app}")
        passed, actual = runner(spec, input)
        checks.append({"field": f"extra_checks.{app}", "expected": spec, "actual": actual, "passed": bool(passed)})
    return checks


# --------------------------------------------------------------------------- task class


class OM2RLTask(BaseTask):
    """One RL record; ``record`` is injected per generated subclass by ``make_task``."""

    record: dict[str, Any] = {}
    scope = "S2"
    objective = "hybrid"
    composition = "transfer"

    def _create_sampler(self):
        return None

    async def setup(self, env: Any, *, warm: bool = True):
        await super().setup(env, warm=warm)
        await env.go_home()
        return await env.get_observation()

    def check_goals(self, input: JudgeInput) -> list[dict[str, Any]]:
        verify = self.record["verify"]
        checks = [_assertion_check(assertion, input) for assertion in verify["assertions"]]
        checks.extend(run_extra_checks(verify.get("extra_checks"), input))
        return checks

    def get_expected_changes(self, input: JudgeInput) -> list[str]:
        del input
        return list(self.record["verify"].get("expected_changes") or [])


def make_task(record: dict[str, Any]) -> OM2RLTask:
    task = record["task"]
    cls = type(
        record["task_id"],
        (OM2RLTask,),
        {
            "__module__": __name__,
            "record": record,
            "_suite": SUITE,
            "templates": [task["instruction"]],
            "apps": list(task["apps"]),
            "max_steps": int(task.get("max_steps") or 45),
            "difficulty": task.get("difficulty") or "L3",
            "expected_changes": list(record["verify"].get("expected_changes") or []),
        },
    )
    return cls()


def task_from_id(task_id: str, path: str = DEFAULT_RL_PATH) -> OM2RLTask:
    """``om2rl.rl_0001`` or ``rl_0001``."""

    return make_task(load_records(path)[task_id.split(".", 1)[-1]])
