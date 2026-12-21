"""Train-only verifier admission using independent mutations of real-format stores."""

import copy
import gzip
import json

import pytest

from mobilegym_agent import repair
from om2rl import make_task


def test_group_audit_reads_all_zero_episodes_and_leaves_eval_out(tmp_path, monkeypatch):
    from mobilegym_agent import group_repair
    from mobilegym_agent.app import advantage

    task = note_task()
    root = tmp_path / "repair"
    (root / "evidence").mkdir(parents=True)
    first = [{"task_id": task.id, "session_id": str(i), "group_id": "train:example"} for i in range(8)]
    for m in first:
        ev = episode(task, "未完成")
        ev["raw_reward"] = 0
        (root / "evidence" / (m["session_id"] + ".json.gz")).write_bytes(gzip.compress(json.dumps(ev).encode()))
    def propose(_, key, prompt, timeout):
        rows = prompt["compare_these_eight_episodes"]
        assert len(rows) == 8 and [r["old_reward"] for r in rows] == [0] * 8
        assert all(r["diff_ref"] in prompt["evidence_by_ref"] and r["final_env_ref"] in prompt["evidence_by_ref"] for r in rows)
        return {"text": '{"operation":null}'}
    monkeypatch.setattr(repair, "request_model", propose)
    scores, audit = group_repair.review(first, [0] * 8, task, root)
    assert audit["queried"] and not audit["accepted"] and scores == [0] * 8
    monkeypatch.setenv("MOBILEGYM_REPAIR", "1")
    monkeypatch.setattr(repair, "repair_group", lambda *_: (_ for _ in ()).throw(AssertionError("eval repaired")))
    eval_results = advantage.compute_advantages([{"t": {"rollout_mode": "eval", "outcome": i}} for i in (0, 1)])
    assert [r["t"] > 0 for r in eval_results] == [False, True]


def test_message_price_rule_uses_each_episodes_unchanged_business_value():
    from mobilegym_agent import group_repair as gr
    task = make_task({"task_id": "price-test", "task": {"instruction": "打开瑞幸咖啡，看青柠冰茶的价格。然后打开微信，把价格告诉小王。",
                      "apps": ["luckin", "wechat"]}, "verify": wechat_task().record["verify"]})
    ep = wechat_episode(task, "青柠冰茶，15元。")
    for side in ("before", "after"):
        ep[side]["apps"]["luckin"] = {"products": [{"id": "p", "name": "青柠冰茶", "price": 15.0}]}
    rule = {"field": gr.VALUE_FIELD, "source": "luckin.products.price"}
    assert gr._admit(task, [ep], rule) == (rule, "accepted")
    assert gr._number_verdict(task, ep, rule)
    for side in ("before", "after"):
        ep[side]["apps"]["luckin"]["products"][0]["price"] = 16
    assert gr._number_verdict(task, ep, rule) is False
    ep["after"]["apps"]["luckin"]["products"][0]["price"] = 15
    assert gr._number_verdict(task, ep, rule) is None


def test_elapsed_days_report_counts_inclusive_start_and_preserves_paraphrases():
    from mobilegym_agent import group_repair as gr
    from datetime import datetime, timezone
    task = make_task({"task_id": "elapsed-test", "task": {"instruction": "打开倒数日，看开始记录过了多少天。然后打开微信，把天数告诉小王。",
                      "apps": ["daysmatter", "wechat"]}, "init": {"simulated_time": "2026-07-12 09:00:00"},
                      "verify": wechat_task(["开始记录"]).record["verify"]})
    ep = wechat_episode(task, "开始记录")
    day = int(datetime(2026, 7, 10, tzinfo=timezone.utc).timestamp() * 1000)
    for side in ("before", "after"):
        ep[side]["apps"]["daysmatter"] = {"events": [{"id": "event", "title": "开始记录", "targetDate": day, "plusOne": True}]}
    rule = {"field": gr.VALUE_FIELD, "source": gr.DAYS_SOURCE}
    assert repair.baseline(ep, task)
    assert gr._admit(task, [ep], rule) == (rule, "accepted")
    assert gr._number_verdict(task, ep, rule) is False
    msg = ep["after"]["apps"]["wechat"]["chats"][0]["messages"][-1]
    msg["content"] = "开始记录已经3天了。"
    assert gr._number_verdict(task, ep, rule) is True
    msg["content"] = "开始记录这件事，今天是第三天。"
    assert gr._number_verdict(task, ep, rule) is None
    assert gr._reported_polarity("A7M4有没有验货宝？有。", "验货宝") is None


def note_task():
    return make_task(
        {
            "task_id": "test_repair",
            "task": {"instruction": "新建笔记「提纲」，正文写先讲问题再讲方法。", "apps": ["notes"]},
            "verify": {
                "expected_changes": ["apps.notes.notes"],
                "assertions": [
                    {
                        "field": "title",
                        "source": "apps",
                        "path": "notes.notes",
                        "op": "new_contains",
                        "expected": {"title": "提纲"},
                    }
                ],
            },
        }
    )


def episode(task, body):
    before = {"apps": {"notes": {"notes": []}}, "os": {}, "route": {}}
    after = {
        "apps": {"notes": {"notes": [{"id": "n1", "title": "提纲", "content": body}]}},
        "os": {},
        "route": {},
    }
    return {
        "task": task.id,
        "instruction": task.description,
        "channel": "hybrid",
        "before": before,
        "after": after,
        "raw_reward": 1,
        "answer": None,
    }


def direct_note_review(root, *, mode="direct"):
    from mobilegym_agent.grounded.online import EMPTY, load_state, run_direct

    task = note_task()
    req = {
        "mode": mode,
        "raw": [1, 1, 0, 0, 0, 0, 0, 0],
        "ids": [f"session-{i}" for i in range(8)],
        "patch": EMPTY,
    }
    episodes = [
        episode(task, "先讲方法再讲问题"),
        episode(task, "先讲问题再讲方法"),
    ] + [None] * 6
    state = load_state(EMPTY, task.id)
    return req, run_direct(root, req, task, "test-group", state, episodes)


@pytest.mark.parametrize(
    "phase,repaired", [("execute", True), ("execute", False), ("compile", True)]
)
def test_direct_review_retries_patch_errors_once(tmp_path, phase, repaired):
    req, review = direct_note_review(tmp_path)
    stage, original = next(review)
    assert stage == "direct"
    broken = (
        "def verifier(traj):\n"
        "    for note in new('notes.notes'):\n"
        "        if note['content'] != '先讲问题再讲方法':\n"
        "            return False\n"
        "    return traj['diff'].get('apps.notes.notes')"
        if phase == "execute"
        else "if len(diff()) == "
    )
    reached_limit = phase == "compile"
    stage, retry = review.send({"text": broken, "output_tokens": 680 if reached_limit else 50})
    assert stage == "direct_retry"
    assert retry["previous_response"] == broken
    assert retry["reached_output_limit"] is reached_limit
    assert retry["patch_errors"][0]["phase"] == phase
    if phase == "execute":
        assert retry["task"] == original["task"] and retry["verify"] == original["verify"]
        assert retry["reward"] == original["reward"]
        assert "AttributeError" in retry["patch_errors"][0]["error"]
        assert retry["patch_errors"][0]["positions"] == [2]
        assert retry["patch_errors"][0]["code_line"].startswith("return traj['diff'].get")
        assert retry["failing_env_examples"] == {2: original["env_diff"][1]}
    else:
        assert all(retry[key] == value for key, value in original.items())
    fixed = (
        "for note in new('notes.notes'):\n"
        "    if note['content'] != '先讲问题再讲方法':\n"
        "        return False\n"
        "return None"
    )
    with pytest.raises(StopIteration) as done:
        review.send({"text": fixed if repaired else broken})
    result = done.value.value
    assert result["accepted"] is repaired
    assert result["rewards"] == ([0, *req["raw"][1:]] if repaired else req["raw"])
    if not repaired:
        assert result["patch"] == req["patch"]


@pytest.mark.parametrize(
    "answer,reason", [("不能改，证据不足", "model_declined"), ("return None", "no_reward_change")]
)
def test_direct_review_finishes_without_retry_when_there_is_no_error(tmp_path, answer, reason):
    req, review = direct_note_review(tmp_path)
    next(review)
    with pytest.raises(StopIteration) as done:
        review.send({"text": answer})
    assert done.value.value["reason"] == reason
    assert done.value.value["rewards"] == req["raw"]


def test_native_review_runs_original_verifier_and_saves_json(tmp_path):
    from mobilegym_agent.grounded.online import load_state

    req, review = direct_note_review(tmp_path, mode="native")
    stage, payload = next(review)
    assert stage == "native"
    patch = {"assertions": [{
        "field": "新增提纲的完整正文",
        "source": "apps",
        "path": "notes.notes",
        "op": "new_contains",
        "expected": {"title": "提纲", "content": "先讲问题再讲方法"},
    }]}
    with pytest.raises(StopIteration) as done:
        review.send({"text": json.dumps(patch, ensure_ascii=False)})
    result = done.value.value
    assert result["reason"] == "native_patch"
    assert result["rewards"] == [0, *req["raw"][1:]]
    state = load_state(result["patch"], note_task().id)
    rule, = state["native_rules"].values()
    verify = rule["verify"]
    assert verify["assertions"] == payload["verify"]["assertions"] + patch["assertions"]
    assert verify["expected_changes"] == payload["verify"]["expected_changes"]


@pytest.mark.parametrize("anchored", [True, False])
def test_structured_review_recomputes_downgrades_from_saved_state(tmp_path, anchored):
    from mobilegym_agent.grounded.online import EMPTY, load_state, run_direct

    task = note_task()
    req = {"mode": "structured", "raw": [1, 1, 1, 0, 0, 0, 0, 0],
           "ids": [f"session-{i}" for i in range(8)], "patch": EMPTY}
    wrong = "先讲方法再讲问题"
    expected = "先讲问题再讲方法"
    episodes = [episode(task, wrong), episode(task, expected), episode(task, wrong)] + [None] * 5
    review = run_direct(tmp_path, req, task, "test-group", load_state(EMPTY, task.id), episodes)
    stage, payload = next(review)
    assert stage == "structured"
    assert payload["reward"] == req["raw"]
    assert payload["env_diff"][2]["same_as"] == 1
    assert payload["group_changes"]["notes.notes"]["added_by_position"] == {1: 1, 2: 1, 3: 1}
    proposal = {"kind": "field", "path": "notes.notes", "field": "content", "expected": expected,
                "match": {"title": "提纲"}, "quote": f"正文写{expected}",
                "positions": [1, 2] if anchored else [2]}
    with pytest.raises(StopIteration) as done:
        review.send({"text": json.dumps(proposal, ensure_ascii=False)})
    result = done.value.value
    if anchored:
        assert result["reason"] == "structured_patch"
        assert result["rewards"] == [0, 1, 0, 0, 0, 0, 0, 0]
    else:
        assert result["reason"] == "scope_mismatch"
        assert result["rewards"] == req["raw"]


def test_structured_counts_actual_additions_and_allowed_removal():
    from mobilegym_agent.grounded.structured import rejects

    def saved(before, after):
        return {"before": {"apps": {"app": {"items": before}}},
                "after": {"apps": {"app": {"items": after}}}}

    count = {"kind": "count", "path": "app.items", "expected": 1}
    ep = saved([{"id": "old", "quantity": 1}],
               [{"id": "old", "quantity": 3}, {"id": "new", "quantity": 1}])
    assert not rejects(count, ep)
    assert rejects({**count, "match": {"id": "old"}, "quantity_field": "quantity"}, ep)

    keep = {"kind": "preserve", "path": "app.items", "allowed_removals": [{"id": "target"}]}
    target, other = {"id": "target"}, {"id": "other"}
    assert not rejects(keep, saved([target, other], [other]))
    assert rejects(keep, saved([target, other], []))


def test_structured_local_journals_without_registering_a_patch(tmp_path, monkeypatch):
    from mobilegym_agent.grounded.online import EMPTY, review, run_direct

    task = note_task()
    first = [{"session_id": f"session-{i}"} for i in range(8)]
    raw = [1, 1, 0, 0, 0, 0, 0, 0]
    expected = "先讲问题再讲方法"
    episodes = [episode(task, "错的正文"), episode(task, expected)] + [None] * 6
    patch = {"kind": "field", "path": "notes.notes", "field": "content", "expected": expected,
             "quote": f"正文写{expected}", "positions": [1]}

    def request_model(root, key, req, timeout):
        assert req["patch"] == EMPTY
        state = {"task": task.id, "version": 0, "rules": {}}
        group = run_direct(root, req, task, key, state, episodes)
        assert next(group)[0] == "structured"
        with pytest.raises(StopIteration) as done:
            group.send({"text": json.dumps(patch)})
        return done.value.value

    monkeypatch.setattr(repair, "request_model", request_model)
    for group in (first, [{"session_id": f"next-{i}"} for i in range(8)]):
        rewards, row = review(group, raw, task, tmp_path, mode="structured-local")
        assert rewards == [0, *raw[1:]] and row["patch"] == EMPTY
        assert row["local_flips"] == 1 and row["cross_flips"] == 0
    decision_files = list((tmp_path / "grounded/decisions").glob("*.json"))
    assert len(decision_files) == 2
    assert all("grounded_snapshot" in json.loads(p.read_text())["state"] for p in decision_files)
    assert not (tmp_path / "patches").exists()


def test_structured_binds_quantity_from_old_verifier_and_ignores_history():
    from types import SimpleNamespace

    from mobilegym_agent.grounded.structured import proposal, rejects

    task = SimpleNamespace(description="加购一杯茶", record={"verify": {
        "expected_changes": ["apps.shop.cart"],
        "assertions": [{"path": "shop.cart", "op": "contains", "expected": {"productId": "tea"}}],
    }})
    episode = {
        "before": {"apps": {"shop": {"cart": [], "searchHistory": []}}},
        "after": {"apps": {"shop": {
            "cart": [{"productId": "tea", "quantity": 2}], "searchHistory": ["茶"],
        }}},
    }
    spec = {"kind": "count", "path": "shop.cart", "quote": "加购一杯茶", "positions": [1], "expected": 1}
    check, _, _ = proposal(json.dumps(spec), task, [episode], [0])
    assert check["quantity_field"] == "quantity"
    assert rejects(check, episode)
    with pytest.raises(ValueError, match="history changes alone"):
        proposal(json.dumps({**spec, "path": "shop.searchHistory", "expected": 0}), task, [episode], [0])


def test_native_prompt_uses_original_positions_for_positive_evidence_and_duplicates():
    from mobilegym_agent.grounded.direct import make_query, retry_query

    view = {"deliveries": {"notes": ["正文"]}}
    query = make_query(note_task(), [view] * 4, [0, 1, 0, 1], {}, only_positives=True)
    assert query["env_diff"] == [
        {"position": 2, "reward": 1, **view},
        {"position": 4, "reward": 1, "same_as": 2},
    ]
    retry = retry_query(query, {"text": "invalid"}, [
        {"phase": "execute", "error": "error", "position": 4},
    ], full_group=True)
    assert retry["env_diff"] == query["env_diff"]
    assert retry["patch_errors"][0]["positions"] == [4]


@pytest.mark.parametrize(
    "invalid,error",
    [
        (
            {"extra_checks": {"notes": {"title": "提纲", "equals": "先讲问题再讲方法"}}},
            "extra_checks.notes.equals",
        ),
        (
            {"assertions": [{
                "source": "apps", "path": "notes.notes.messages[0].content",
                "op": "contains", "expected": "提纲",
            }]},
            "assertion paths are unresolved",
        ),
        (
            {"assertions": [{
                "source": "apps", "path": "notes.notes",
                "op": "new_contains", "expected": "先讲问题再讲方法",
            }]},
            "expected object matching record fields",
        ),
    ],
)
def test_native_review_retries_invalid_schema(tmp_path, invalid, error):
    req, review = direct_note_review(tmp_path, mode="native")
    next(review)
    stage, payload = review.send({"text": json.dumps(invalid, ensure_ascii=False)})
    assert stage == "native_retry"
    assert error in payload["patch_errors"][0]["error"]
    with pytest.raises(StopIteration) as done:
        review.send({"text": '{"abstain":true}'})
    assert done.value.value["rewards"] == req["raw"]
    assert not done.value.value["accepted"]


@pytest.mark.parametrize("repaired", [True, False])
def test_native_review_reports_independent_errors_and_allows_three_retries(tmp_path, repaired):
    req, review = direct_note_review(tmp_path, mode="native")
    stage, _ = next(review)
    assert stage == "native"
    note_check = {
        "field": "正文", "source": "apps", "path": "notes.notes", "op": "new_contains",
        "expected": {"title": "提纲", "content": "先讲问题再讲方法"},
    }
    broken = json.dumps({
        "assertions": [
            {**note_check, "path": "notes.missing"},
            {**note_check, "expected": "先讲问题再讲方法"},
        ],
        "extra_checks": {"notes": {"title": "提纲", "equals": "先讲问题再讲方法"}},
    })
    for attempt in range(1, 4):
        stage, retry = review.send({"text": broken})
        assert stage == "native_retry"
        assert retry["retry_attempt"] == attempt and retry["max_retries"] == 3
        errors = [item["error"] for item in retry["patch_errors"]]
        assert len(errors) == 3
        assert any("extra_checks.notes.equals" in error for error in errors)
        assert any("assertion paths are unresolved" in error and "notes.missing" in error for error in errors)
        assert any("notes.notes" in error and "expected object matching record fields" in error for error in errors)

    final = json.dumps({"assertions": [note_check]}) if repaired else broken
    with pytest.raises(StopIteration) as done:
        review.send({"text": final})
    result = done.value.value
    assert result["accepted"] is repaired
    assert result["rewards"] == ([0, *req["raw"][1:]] if repaired else req["raw"])
    decision = json.loads((tmp_path / "grounded/decisions/test-group.json").read_bytes())
    assert len(decision["model_calls"]) == 4
    assert len(decision["model_calls"][0]["validation_errors"]) == 3
    if not repaired:
        assert result["patch"] == req["patch"]


def test_native_worker_disables_thinking_and_preserves_raw_responses(tmp_path, monkeypatch):
    import torch
    from transformers import BatchEncoding
    from mobilegym_agent.grounded import worker

    response_json = '{"assertions":[]}'
    queue = tmp_path / "requests"
    queue.mkdir()
    request = queue / "case.request"
    request.write_text("{}")

    def review(root, payload):
        first = yield "native", payload
        retry = yield "native_retry", {"previous_response": first["text"]}
        (root / "STOP").touch()
        return [first, retry]

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, *, enable_thinking, **kwargs):
            assert enable_thinking is False
            return {"input_ids": [1]}

        def pad(self, features, **kwargs):
            return BatchEncoding({"input_ids": torch.tensor([row["input_ids"] for row in features])})

        def decode(self, tokens, *, skip_special_tokens):
            assert tokens == [2, 3]
            return response_json if skip_special_tokens else response_json + "<|im_end|>"

    class Model:
        device = torch.device("cpu")

        def generate(self, *, input_ids, **kwargs):
            return torch.cat((input_ids, torch.tensor([[2, 3, 0]])), dim=1)

    monkeypatch.setattr(worker, "run_request", review)
    worker.serve(queue, Tokenizer(), Model())
    responses = json.loads(request.with_suffix(".response").read_bytes())
    assert len(responses) == 2
    for response in responses:
        assert response["text"] == response_json
        assert response["raw_response"] == response_json + "<|im_end|>"


def test_current_group_is_rescored_only_after_independent_acceptance(tmp_path, monkeypatch):
    task = note_task()
    correct = episode(task, "先讲问题再讲方法")
    wrong = episode(task, "先讲方法再讲问题")
    wrong["after"]["apps"]["notes"]["notes"].append(
        {"id": "other", "title": "无关笔记", "content": "先讲问题再讲方法"}
    )
    patch = {"field": "notes.notes.content", "value": "先讲问题再讲方法"}
    assert repair.admit([correct, wrong], patch, task) == (True, "accepted")
    assert not repair.admit([correct, wrong], dict(patch, value="先讲方法再讲问题"), task)[0]
    assert not repair.admit([correct, wrong], {"field": "notes.notes.id", "value": "n1"}, task)[0]

    def propose(root, key, prompt):
        assert set(prompt) == {"instruction", "disagreements"}
        assert "notes.notes.content" in prompt["disagreements"]
        return {"text": json.dumps(patch), "input_tokens": 100, "output_tokens": 20}

    monkeypatch.setattr(repair, "request_model", propose)
    monkeypatch.setattr(repair, "task_from_id", lambda _: task)
    root = tmp_path / "repair/evidence"
    root.mkdir(parents=True)
    for i, ev in enumerate([correct, wrong]):
        (root / f"s{i}.json.gz").write_bytes(gzip.compress(json.dumps(ev).encode()))
    sessions = [{"turn": {"task_id": task.id, "session_id": f"s{i}"}} for i in range(3)]
    rewards, audit = repair.repair_group(sessions, [1.0, 1.0, 0.0], tmp_path)
    assert rewards == [1.0, 0.0, 0.0] and audit["accepted"] and audit["flips"] == 1
    assert repair.repair_group(sessions, [1.0, 1.0, 0.0], tmp_path) == (rewards, audit)


def test_incomparable_starts_never_call_model(tmp_path, monkeypatch):
    task = note_task()
    root = tmp_path / "repair/evidence"
    root.mkdir(parents=True)
    sessions = []
    for i in range(2):
        ev = episode(task, "a" if i else "b")
        ev["before"]["apps"]["notes"]["settings"] = {"showWordCount": bool(i)}
        (root / f"s{i}.json.gz").write_bytes(gzip.compress(json.dumps(ev).encode()))
        sessions.append({"turn": {"task_id": task.id, "session_id": f"s{i}"}})
    monkeypatch.setattr(repair, "task_from_id", lambda _: task)
    rewards, audit = repair.repair_group(sessions, [1.0, 1.0], tmp_path)
    assert rewards == [1.0, 1.0] and audit["reason"] == "incomparable_initial_states" and not audit["queried"]


def wechat_task(contains=()):
    return make_task(
        {
            "task_id": "test_wechat_content",
            "task": {"instruction": "在微信给小王发消息「你好」。", "apps": ["wechat"]},
            "verify": {
                "expected_changes": ["apps.wechat.chats"],
                "assertions": [
                    {"field": "聊天变动", "source": "apps", "path": "wechat.chats", "op": "changed"}
                ],
                "extra_checks": {"wechat": {"contact": "小王", "contains": list(contains)}},
            },
        }
    )


def wechat_episode(task, text):
    old = {"id": "old", "senderId": "me", "type": "text", "content": "你好"}
    chats = [
        {"id": name, "user": {"name": name, "wxid": name}, "messages": [old]} for name in ("小王", "小李")
    ]
    before = {"apps": {"wechat": {"user": {"wxid": "me"}, "chats": chats}}, "os": {}, "route": {}}
    after = copy.deepcopy(before)
    if text is not None:
        after["apps"]["wechat"]["chats"][0]["messages"].append(dict(old, id="new", content=text))
    return {
        "before": before,
        "after": after,
        "answer": None,
        "instruction": task.description,
        "task": task.id,
        "raw_reward": int(text is not None),
        "channel": "hybrid",
    }


def test_goal_audit_checks_content_without_natural_disagreement(tmp_path, monkeypatch):
    task = wechat_task()
    candidate = {"field": "wechat.messages.content", "value": "你好"}
    sid_list = ["correct", "no-send"]
    sessions = [{"turn": {"task_id": task.id, "session_id": sid}} for sid in sid_list]
    directory = tmp_path / "repair/evidence"
    directory.mkdir(parents=True)
    for sid, text in zip(sid_list, ["你好", None]):
        ev = wechat_episode(task, text)
        (directory / f"{sid}.json.gz").write_bytes(gzip.compress(json.dumps(ev).encode()))

    def propose(root, key, prompt):
        assert prompt["verifier"]["extra_checks"]["wechat"]["contains"] == []
        first, second = prompt["episodes"]
        assert first["old_reward"] == 1 and second["old_reward"] == 0
        assert first["added"]["wechat.messages"] == [{"recipient": "小王", "content": "你好"}]
        assert second["added"] == {} and candidate["field"] in prompt["candidate_fields"]
        return {"text": json.dumps(candidate)}

    monkeypatch.setenv("MOBILEGYM_GOAL_AUDIT", "1")
    monkeypatch.setattr(repair, "request_model", propose)
    monkeypatch.setattr(repair, "task_from_id", lambda _: task)
    rewards, audit = repair.repair_group(sessions, [1.0, 0.0], tmp_path)
    assert rewards == [1.0, 0.0] and audit["accepted"]
    patch = audit["patch"]
    assert patch["recipient"] == "小王"
    wrong = wechat_episode(task, "再见")
    chats = wrong["after"]["apps"]["wechat"]["chats"]
    chats[0]["messages"].append({"id": "incoming", "senderId": "小王", "type": "text", "content": "你好"})
    chats[1]["messages"].append({"id": "elsewhere", "senderId": "me", "type": "text", "content": "你好"})
    assert repair.baseline(wrong, task) and not repair.patch_passes(wrong, patch, task)
    assert repair.admit([wrong], patch, task, goal_audit=True) == (True, "accepted")
    strict = wechat_task(["你好"])
    assert repair.admit([wechat_episode(strict, "你好")], patch, strict, goal_audit=True)[0]
    strict.record["verify"]["assertions"].append({
        "field": "正文", "source": "apps", "op": "eq", "expected": "你好",
        "path": "wechat.chats[id=小王].messages[id=new].content",
    })
    assert repair.baseline(wechat_episode(strict, "你好"), strict)
    assert not repair.admit([wechat_episode(strict, "你好")], patch, strict, goal_audit=True)[0]
