"""Declarative verifier on synthetic states (needs bench_env on PYTHONPATH)."""

from __future__ import annotations

import copy
from datetime import datetime
from types import SimpleNamespace

import om2rl
from bench_env.task.judge import JudgeInput


def _judge(record, init_apps, final_apps):
    task = om2rl.make_task(record)
    init = SimpleNamespace(state={"apps": init_apps, "os": {}}, route={})
    final = SimpleNamespace(state={"apps": final_apps, "os": {}}, route={})
    return task.evaluate(JudgeInput(init_obs=init, last_obs=final))


def _record(apps, assertions, expected_changes, extra=None):
    return {
        "task_id": "rl_test",
        "task": {"instruction": "x", "apps": apps, "max_steps": 30},
        "init": {"simulated_time": "2026-07-12 09:00:00", "setup_profiles": [], "prepare_state": None, "assertion_initials": []},
        "verify": {"assertions": assertions, "expected_changes": expected_changes, "extra_checks": extra},
    }


NOTES_INIT = {"notes": {"notes": [{"id": "xn_1", "title": "购物清单", "content": "牛奶"}]}}
NOTES_REC = _record(
    ["notes"],
    [{"field": "n", "source": "apps", "path": "notes.notes", "op": "new_contains", "expected": {"title": "开题三个问题"}}],
    ["apps.notes.notes"],
    {"notes": {"title": "开题三个问题", "contains": ["失败案例、数"], "not_contains": ["购物清单"]}},
)


def _with_note(content):
    final = copy.deepcopy(NOTES_INIT)
    final["notes"]["notes"].append({"id": "n2", "title": "开题三个问题", "content": content})
    return final


def test_notes_extra_check():
    assert not _judge(NOTES_REC, NOTES_INIT, NOTES_INIT).success
    assert _judge(NOTES_REC, NOTES_INIT, _with_note("失败案例、数据来源、基线")).success
    assert not _judge(NOTES_REC, NOTES_INIT, _with_note("基线")).success
    assert not _judge(NOTES_REC, NOTES_INIT, _with_note("失败案例、数据 购物清单")).success


WX_INIT = {
    "wechat": {
        "user": {"wxid": "me"},
        "chats": [{"id": "wx_lina", "user": {"wxid": "wx_lina", "name": "李娜"},
                   "messages": [{"id": "m1", "type": "text", "content": "在吗 228", "senderId": "wx_lina"}]}],
    }
}
WX_REC = _record(
    ["ctrip", "wechat"],
    [{"field": "w", "source": "apps", "path": "wechat.chats", "op": "changed", "expected": True}],
    ["apps.wechat.chats"],
    {"wechat": {"contact": "李娜", "contains": ["960"], "not_contains": ["228"]}},
)


def _with_message(content, sender="me"):
    final = copy.deepcopy(WX_INIT)
    final["wechat"]["chats"][0]["messages"].append({"id": "m2", "type": "text", "content": content, "senderId": sender})
    return final


def test_wechat_extra_check_uses_only_new_messages_sent_by_me():
    assert _judge(WX_REC, WX_INIT, _with_message("现价 960 元")).success  # old "228" from her is ignored
    assert not _judge(WX_REC, WX_INIT, _with_message("原价 228，现价 960")).success
    assert not _judge(WX_REC, WX_INIT, _with_message("960", sender="wx_lina")).success


CAL_REC = _record(
    ["calendar"],
    [{"field": "c", "source": "apps", "path": "calendar.events", "op": "new_contains",
      "expected": {"title": "备份租房合同复印件", "allDay": False, "reminderMinutesBefore": 15}}],
    ["apps.calendar.events"],
    {"calendar": {"title": "备份租房合同复印件", "all_day": False, "reminder": 15}},
)


def test_calendar_extra_check():
    init = {"calendar": {"events": []}}
    good = {"calendar": {"events": [{"id": "e1", "title": "备份租房合同复印件", "allDay": False, "reminderMinutesBefore": 15}]}}
    bad = {"calendar": {"events": [{"id": "e1", "title": "备份租房合同复印件", "allDay": False, "reminderMinutesBefore": 30}]}}
    assert _judge(CAL_REC, init, good).success
    assert not _judge(CAL_REC, init, bad).success


def _ms(y, m, d, hh=10):
    return int(datetime(y, m, d, hh, tzinfo=om2rl.DEVICE_TZ).timestamp() * 1000)


KAPI_REC = _record(
    ["kapi"],
    [{"field": "k", "source": "apps", "path": "kapi.bills", "op": "new_contains",
      "expected": {"type": "expense", "categoryName": "其他支出", "amount": 34.5, "note": "交还过期药品清单"}}],
    ["apps.kapi.bills"],
    {"kapi": {"type_": "expense", "category_name": "其他支出", "amount": 34.5, "note_contains": "交还过期药品清单", "date_ymd": [2026, 8, 7]}},
)


def test_kapi_extra_check_date_in_device_timezone():
    init = {"kapi": {"bills": [{"id": "b1", "type": "expense", "amount": 70}]}}
    bill = {"id": "b2", "type": "expense", "categoryName": "其他支出", "amount": 34.5, "note": "交还过期药品清单"}
    assert _judge(KAPI_REC, init, {"kapi": {"bills": init["kapi"]["bills"] + [{**bill, "date": _ms(2026, 8, 7, 0)}]}}).success
    assert not _judge(KAPI_REC, init, {"kapi": {"bills": init["kapi"]["bills"] + [{**bill, "date": _ms(2026, 8, 8)}]}}).success


def test_unexpected_change_is_reported_not_gating():
    final = _with_note("失败案例、数据来源")
    final["notes"]["settings"] = {"fontSize": 20}  # outside expected_changes (apps.notes.notes)
    judge = _judge(NOTES_REC, NOTES_INIT, final)
    assert judge.success and not judge.clean
