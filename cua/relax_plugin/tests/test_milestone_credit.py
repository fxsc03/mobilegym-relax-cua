"""Unit tests for Milestone Segment Credit and Zero-Diff Loop Pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mobilegym_agent.app.advantage import _compute_group
from mobilegym_agent.milestone_credit import (
    _build_timeline,
    compute_group_turn_advantages,
)


def _step(
    num: int,
    req_id: str,
    *,
    ok: bool = True,
    tool: str = "mobile_use",
    action: str = "click",
    arg_sig: str | None = None,
    r_before: tuple[str, str] = ("desktop", "/"),
    r_after: tuple[str, str] = ("desktop", "/"),
    changes: list | None = None,
    read_sig: str | None = None,
) -> dict:
    return {
        "step": num,
        "request_id": req_id,
        "ok": ok,
        "tool": tool,
        "action": action,
        "arg_sig": arg_sig or f"sig_{num}",
        "ui_effect": "navigation",
        "route_before": {"app": r_before[0], "path": r_before[1]},
        "route_after": {"app": r_after[0], "path": r_after[1]},
        "changes": changes or [],
        "read_sig": read_sig,
    }


def test_demoted_false_positive_prefix_shielding():
    # True success sets 07:30 alarm with note "早会" (distinct random IDs across trajectories).
    succ_packet = {
        "task_id": "om2rl.rl_alarm",
        "apps": ["clock"],
        "steps": [
            _step(1, "s1", r_before=("desktop", "/"), r_after=("clock", "/")),
            _step(
                2, "s2", r_before=("clock", "/"), r_after=("clock", "/"),
                changes=[{
                    "path": "clock.alarms", "key": "alarm_rand_1", "before": None,
                    "after": {"id": "alarm_rand_1", "hour": 7, "minute": 30, "note": "早会", "enabled": True},
                }],
            ),
            _step(3, "s3", action="complete", r_before=("clock", "/"), r_after=("clock", "/")),
        ],
    }
    # Demoted false positive (repaired 1 -> 0): sets 07:30 in 2 GUI edits, forgets note "早会", completes at step 4.
    fail_packet = {
        "task_id": "om2rl.rl_alarm",
        "apps": ["clock"],
        "steps": [
            _step(1, "f1", r_before=("desktop", "/"), r_after=("clock", "/")),
            _step(2, "f2", r_before=("clock", "/"), r_after=("clock", "/edit")),
            _step(
                3, "f3", r_before=("clock", "/edit"), r_after=("clock", "/"),
                changes=[{
                    "path": "clock.alarms", "key": "alarm_rand_2", "before": None,
                    "after": {"id": "alarm_rand_2", "hour": 7, "minute": 30, "note": "", "enabled": True},
                }],
            ),
            _step(4, "f4", action="complete", r_before=("clock", "/"), r_after=("clock", "/")),
        ],
    }

    timelines = [_build_timeline(succ_packet), _build_timeline(fail_packet)]
    overrides, summary = compute_group_turn_advantages(timelines, [1.0, 0.0], [1.0, -1.0])

    assert summary["active"] is True
    assert summary["write_milestones"] >= 2  # alarm_time=7:30 and note="早会"
    assert overrides[0] == {}
    # Steps 1..3 achieved alarm_time=7:30 cleanly and are shielded to 0.0; step 4 (premature complete) keeps -1.0.
    assert overrides[1] == {"f1": 0.0, "f2": 0.0, "f3": 0.0}
    assert "f4" not in overrides[1]


def test_cross_app_read_and_loop_pruning():
    # Succ 1 uses read tool in kapi + GUI in wechat, but has a wrong-app detour (calendar) and revisit loop.
    succ1 = {
        "task_id": "om2rl.rl_cross",
        "apps": ["kapi", "wechat"],
        "steps": [
            _step(1, "a1", r_before=("desktop", "/"), r_after=("kapi", "/")),
            # Wrong-app excursion: desktop/kapi -> calendar -> kapi with zero diff
            _step(2, "a2", r_before=("kapi", "/"), r_after=("calendar", "/")),
            _step(3, "a3", r_before=("calendar", "/"), r_after=("kapi", "/")),
            # Read tool in kapi
            _step(4, "a4", tool="kapi__list_bills", r_before=("kapi", "/"), r_after=("kapi", "/"), read_sig="kapi__list_bills:abc123"),
            # Intra-page typing in wechat MUST NOT be pruned
            _step(5, "a5", r_before=("kapi", "/"), r_after=("wechat", "/chat/lina")),
            _step(6, "a6", action="type", r_before=("wechat", "/chat/lina"), r_after=("wechat", "/chat/lina")),
            _step(
                7, "a7", action="click", r_before=("wechat", "/chat/lina"), r_after=("wechat", "/chat/lina"),
                changes=[{
                    "path": "wechat.messages", "key": "m1", "before": None,
                    "after": {"id": "m1", "contact": "李娜", "text": "241元"},
                }],
            ),
        ],
    }
    # Succ 2 uses GUI detail route in kapi (first visit preserved, second identical revisit loop pruned!)
    succ2 = {
        "task_id": "om2rl.rl_cross",
        "apps": ["kapi", "wechat"],
        "steps": [
            _step(1, "b1", r_before=("desktop", "/"), r_after=("kapi", "/bill/99")),
            _step(2, "b2", r_before=("kapi", "/bill/99"), r_after=("desktop", "/")),
            # Second revisit to already-seen /bill/99 with zero diff -> revisit_loop!
            _step(3, "b3", r_before=("desktop", "/"), r_after=("kapi", "/bill/99")),
            _step(4, "b4", r_before=("kapi", "/bill/99"), r_after=("desktop", "/")),
            # Error turn
            _step(5, "b5", ok=False, tool="protocol", r_before=("desktop", "/"), r_after=("desktop", "/")),
            _step(
                6, "b6", r_before=("desktop", "/"), r_after=("wechat", "/chat/lina"),
                changes=[{
                    "path": "wechat.messages", "key": "m2", "before": None,
                    "after": {"id": "m2", "contact": "李娜", "text": "241元"},
                }],
            ),
        ],
    }
    # Fail trajectory visits kapi /bill/99 (achieving source_read:kapi!), then sends WRONG amount "350元" to 李娜.
    fail = {
        "task_id": "om2rl.rl_cross",
        "apps": ["kapi", "wechat"],
        "steps": [
            _step(1, "c1", r_before=("desktop", "/"), r_after=("kapi", "/")),
            _step(2, "c2", r_before=("kapi", "/"), r_after=("kapi", "/bill/99")),
            _step(3, "c3", r_before=("kapi", "/bill/99"), r_after=("wechat", "/chat/lina")),
            _step(
                4, "c4", r_before=("wechat", "/chat/lina"), r_after=("wechat", "/chat/lina"),
                changes=[{
                    "path": "wechat.messages", "key": "m3", "before": None,
                    "after": {"id": "m3", "contact": "李娜", "text": "350元"},
                }],
            ),
            _step(5, "c5", action="complete", r_before=("wechat", "/chat/lina"), r_after=("wechat", "/chat/lina")),
        ],
    }

    timelines = [_build_timeline(succ1), _build_timeline(succ2), _build_timeline(fail)]
    overrides, summary = compute_group_turn_advantages(timelines, [1.0, 1.0, 0.0], [0.7, 0.7, -1.4])

    assert summary["read_milestones"] == 1
    # Succ1: steps 2 & 3 pruned (wrong_app_loop), steps 5 & 6 (wechat enter + type) NOT pruned!
    assert overrides[0] == {"a2": 0.0, "a3": 0.0}
    # Succ2: first visit b1 and final write b6 preserved; 2-step oscillation (b2,b3) + error turn b5 pruned!
    assert "b1" not in overrides[1] and "b6" not in overrides[1]
    assert overrides[1]["b5"] == 0.0
    assert len(overrides[1]) == 3 and all(v == 0.0 for v in overrides[1].values())
    # Fail: kapi lookup segment c1,c2 shielded to 0.0; c4 wrote dirty "350元" so c3,c4,c5 keep -1.4!
    assert overrides[2] == {"c1": 0.0, "c2": 0.0}


def test_advantage_pipeline_multi_export_integration(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MOBILEGYM_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("MOBILEGYM_MILESTONE_CREDIT", "1")
    monkeypatch.setenv("MOBILEGYM_REPAIR", "0")

    ev_dir = tmp_path / "milestone_credit/evidence"
    ev_dir.mkdir(parents=True)

    (ev_dir / "sid_ok.json").write_text(json.dumps({
        "task_id": "om2rl.t1",
        "apps": ["notes"],
        "steps": [
            _step(1, "ok_1", r_before=("desktop", "/"), r_after=("notes", "/")),
            _step(2, "ok_err", ok=False, r_before=("notes", "/"), r_after=("notes", "/")),
            _step(3, "ok_3", r_before=("notes", "/"), r_after=("notes", "/"), changes=[{
                "path": "notes.notes", "key": "n1", "before": None,
                "after": {"id": "n1", "title": "会议", "content": "纪要"},
            }]),
        ],
    }))
    (ev_dir / "sid_fail.json").write_text(json.dumps({
        "task_id": "om2rl.t1",
        "apps": ["notes"],
        "steps": [
            _step(1, "fl_1", r_before=("desktop", "/"), r_after=("notes", "/")),
            _step(2, "fl_2", r_before=("notes", "/"), r_after=("notes", "/"), changes=[{
                "path": "notes.notes", "key": "n2", "before": None,
                "after": {"id": "n2", "title": "会议", "content": ""},
            }]),
            _step(3, "fl_3", action="complete", r_before=("notes", "/"), r_after=("notes", "/")),
        ],
    }))

    # Simulate VCS multi-export where export_1 replays ok_1 with response_length=0 (context) and commits ok_3
    sessions = [
        {
            "turn_000": {
                "task_id": "om2rl.t1", "session_id": "sid_ok", "outcome": 1.0, "rollout_mode": "train",
                "agentic_trace": {"turns": [
                    {"request_id": "ok_1", "response_length": 40},
                    {"request_id": "ok_err", "response_length": 25},
                ]},
            },
            "turn_001": {
                "task_id": "om2rl.t1", "session_id": "sid_ok", "outcome": 1.0, "rollout_mode": "train",
                "agentic_trace": {"turns": [
                    {"request_id": "ok_1", "response_length": 0},
                    {"request_id": "ok_3", "response_length": 50},
                ]},
            },
        },
        {
            "turn_000": {
                "task_id": "om2rl.t1", "session_id": "sid_fail", "outcome": 0.0, "rollout_mode": "train",
                "agentic_trace": {"turns": [
                    {"request_id": "fl_1", "response_length": 30},
                    {"request_id": "fl_2", "response_length": 35},
                    {"request_id": "fl_3", "response_length": 20},
                ]},
            },
        },
    ]

    result = _compute_group(sessions, repair_enabled=False, milestone_enabled=True)
    pos_adv = result[0]["turn_001"]["advantage"]
    assert isinstance(pos_adv, float) and pos_adv > 0
    assert result[0]["turn_000"]["advantage"] == [pos_adv, 0.0]

    fail_adv_list = result[1]["turn_000"]["advantage"]
    assert fail_adv_list[0] == 0.0 and fail_adv_list[1] == 0.0
    assert fail_adv_list[2] < 0.0


def test_unhashable_list_and_dict_fields_in_inserted_records():
    # Regression test for list/dict values (e.g. repeat=['mon','tue'], spec={'cup':'large'}) in inserted records.
    succ = {
        "task_id": "om2rl.rl_list_fields",
        "apps": ["luckin"],
        "steps": [
            _step(1, "s1", r_before=("desktop", "/"), r_after=("luckin", "/"), changes=[{
                "path": "luckin.cart", "key": "item_1", "before": None,
                "after": {
                    "id": "item_1", "name": "生椰拿铁",
                    "tags": ["热销", "推荐"], "spec": {"temp": "冰", "sugar": "少甜"},
                },
            }]),
        ],
    }
    fail = {
        "task_id": "om2rl.rl_list_fields",
        "apps": ["luckin"],
        "steps": [
            _step(1, "f1", r_before=("desktop", "/"), r_after=("luckin", "/"), changes=[{
                "path": "luckin.cart", "key": "item_2", "before": None,
                "after": {
                    "id": "item_2", "name": "生椰拿铁",
                    "tags": ["热销", "推荐"], "spec": {"temp": "热", "sugar": "标准"},
                },
            }]),
        ],
    }
    timelines = [_build_timeline(succ), _build_timeline(fail)]
    overrides, summary = compute_group_turn_advantages(timelines, [1.0, 0.0], [1.0, -1.0])
    assert summary["active"] is True
    assert summary["write_milestones"] == 3
    assert overrides == [{}, {}]

