"""Leaf-export and advantage rules (no bench_env / Relax needed: run with app/ stubs)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path


APP = Path(__file__).resolve().parents[1] / "mobilegym_agent" / "app"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, APP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_agent():
    # agent.py imports bench_env at module level; stub just enough to import it.
    for mod in [
        "bench_env", "bench_env.hybrid_agent", "bench_env.hybrid_agent.artifacts", "bench_env.hybrid_agent.modes",
        "bench_env.hybrid_agent.qwen35_session", "bench_env.hybrid_agent.runtime", "bench_env.hybrid_benchmark",
        "bench_env.hybrid_benchmark.runner", "bench_env.llm", "bench_env.task", "bench_env.task.judge",
        "bench_env.task.registry",
    ]:
        sys.modules.setdefault(mod, types.ModuleType(mod))
    stubs = {
        "bench_env.hybrid_agent.artifacts": ["HybridArtifactRecorder"],
        "bench_env.hybrid_agent.qwen35_session": ["Qwen35SessionAgent"],
        "bench_env.hybrid_agent.runtime": ["HybridAgentRuntime"],
        "bench_env.hybrid_benchmark.runner": ["HybridBenchmarkConfig", "_create_env"],
        "bench_env.llm": ["LLMClient"],
        "bench_env.task.judge": ["JudgeInput"],
        "bench_env.task.registry": ["TaskRegistry"],
    }
    for mod, names in stubs.items():
        for name in names:
            setattr(sys.modules[mod], name, type(name, (), {}))
    sys.modules["bench_env.hybrid_agent.modes"].HYBRID_MODE = "hybrid"
    sys.modules["bench_env.hybrid_agent.qwen35_session"].COLLAPSED_SCREENSHOT_TEXT = "This screenshot has been collapsed."
    return _load("agent")


def _record(*messages):
    return {"messages": list(messages), "tools": [{"name": "mobile_use"}], "chat_template_kwargs": {"enable_thinking": True}}


def test_leaf_records_drops_strict_prefixes_only():
    agent = _load_agent()
    sys_msg, u = {"role": "system", "content": "s"}, {"role": "user", "content": "u"}
    a1, t1 = {"role": "assistant", "content": "a1<|im_end|>"}, {"role": "tool", "content": "t1"}
    a1_stripped = {"role": "assistant", "content": "a1"}
    linear = [_record(sys_msg, u, a1), _record(sys_msg, u, a1, t1, {"role": "assistant", "content": "a2"})]
    assert agent.leaf_records(linear) == [1]
    diverged = [_record(sys_msg, u, a1), _record(sys_msg, u, a1_stripped, t1, {"role": "assistant", "content": "a2"})]
    assert agent.leaf_records(diverged) == [0, 1]
    other_tools = [linear[0], {**linear[1], "tools": []}]
    assert agent.leaf_records(other_tools) == [0, 1]
    assert agent.leaf_records([]) == []


def test_group_advantages_zero_for_uniform_or_invalid_groups():
    adv = _load("advantage")
    values, valid = adv.group_advantages([1.0, 0.0, 0.0, 0.0])
    assert valid and values[0] > 0 > values[1] and abs(sum(values)) < 1e-6
    assert adv.group_advantages([1.0, 1.0]) == ([0.0, 0.0], False)
    assert adv.group_advantages([0.0, None]) == ([0.0, 0.0], False)
    values, valid = adv.group_advantages([1.0, None, 0.0])
    assert valid and values[1] == 0.0


def test_compute_advantages_broadcasts_to_every_export(monkeypatch):
    adv = _load("advantage")
    monkeypatch.delenv("MOBILEGYM_RUN_DIR", raising=False)
    sessions = [
        {"turn_000": {"outcome": 1.0}, "turn_003": {"outcome": 1.0}},
        {"turn_000": {"outcome": 0.0}},
    ]
    out = adv.compute_advantages(sessions)
    assert set(out[0]) == {"turn_000", "turn_003"} and out[0]["turn_000"] == out[0]["turn_003"] > 0
    assert out[1]["turn_000"] < 0


def test_im_end_kept_until_first_collapse():
    agent = _load_agent()
    raw = {"role": "assistant", "content": "x</tool_call><|im_end|>"}
    image = {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}
    collapsed = {"role": "tool", "content": [{"type": "text", "text": "This screenshot has been collapsed."}]}
    assert not agent._has_collapsed_screenshot([raw, image])
    assert agent._has_collapsed_screenshot([collapsed, raw])
    assert agent._strip_im_end(raw)["content"] == "x</tool_call>"
    assert agent._strip_im_end(image) is image


def test_vcs_client_exports_segments_with_one_reward(monkeypatch):
    from types import SimpleNamespace

    import pytest

    pytest.importorskip("relax.utils.visual_context")
    agent = _load_agent()
    monkeypatch.setenv("RELAX_VCS", "1")
    monkeypatch.setenv("RELAX_VCS_KEEP_IMAGES", "2")
    monkeypatch.setenv("RELAX_VCS_PRUNE_IMAGES", "2")
    requests = []

    def chat(self, *, messages, args):
        requests.append(messages)
        answer = {
            "role": "assistant", "content": f"answer-{len(requests)}<|im_end|>",
            "tool_calls": None, "reasoning_content": None,
        }
        return SimpleNamespace(content=answer["content"], raw={
            "choices": [{"message": answer, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 2},
        })

    monkeypatch.setattr(agent.LLMClient, "chat", chat, raising=False)
    llm = agent.RelaxLLMClient()
    source = [{"role": "system", "content": "rules"}, {"role": "user", "content": "task"}]
    for turn in range(8):
        source.append({"role": "tool", "tool_call_id": f"call-{turn}", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{turn}"}},
            {"type": "text", "text": f"observation-{turn}"},
        ]})
        reply = llm.chat(messages=source)
        # Qwen35SessionAgent omits the SDK's optional null fields.
        source.append({"role": "assistant", "content": reply.content})
    llm.visual_context.finish("done")
    result = {
        "turn_records": llm.turn_records, "segment_records": llm.visual_context.records,
        "summary": {"task_id": "task", "reward": 1, "env_error": None, "steps": 8},
    }
    exports = agent.build_export(result, "session", "train")
    assert len(requests) == 8 and len(exports) == 3
    assert [e["metadata"]["vcs_segment"]["new_answers"] for e in exports] == [4, 2, 2]
    assert sum("reward" in e for e in exports) == 1
    assert all(e["metadata"]["session_id"] == "session" for e in exports)
    assert len(agent.build_export(result, "session", "eval")) == 1
    assert requests[1][4]["content"] == "answer-1<|im_end|>"
    assert all(not m["content"].endswith(agent.IM_END) for m in requests[4] if m["role"] == "assistant")
    assert [m for m in requests[5] if m["role"] == "assistant"][-1]["content"] == "answer-5<|im_end|>"


def test_training_budget_override_preserves_evaluation_budget(monkeypatch):
    from mobilegym_agent.app.agent import _episode_max_steps
    monkeypatch.setenv("MOBILEGYM_TASK_MAX_STEPS", "55")
    monkeypatch.setenv("RELAX_ROLLOUT_MODE", "train")
    for budget in (34, 42, 45, 55):
        assert _episode_max_steps(budget, 0, None) == 55
    assert _episode_max_steps(34, 8, None) == 8
    assert _episode_max_steps(34, 0, 42) == 42
    monkeypatch.setenv("RELAX_ROLLOUT_MODE", "eval")
    assert _episode_max_steps(34, 0, None) == 34
