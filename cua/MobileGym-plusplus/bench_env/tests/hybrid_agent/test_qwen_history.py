from bench_env.hybrid_agent.qwen35_session import _parse_model_output


def test_tagged_qwen_reasoning_is_stored_once_with_native_tool_call():
    thought = "需要打开笔记。"
    call = {"id": "call_1", "type": "function",
            "function": {"name": "mobile_use", "arguments": '{"action":"click"}'}}
    raw = {"choices": [{"message": {"reasoning_content": thought, "content": None, "tool_calls": [call]}}]}
    content = f"<think>{thought}</think>\n"
    action, call_id, history = _parse_model_output(raw, content, reasoning_in_content=True)
    assert history == {"role": "assistant", "content": content, "tool_calls": [call]}
    assert action == {"name": "mobile_use", "arguments": {"action": "click"}}
    assert call_id == "call_1"


def test_separate_reasoning_is_preserved_when_absent_from_content():
    raw = {"choices": [{"message": {"reasoning_content": "先检查余额", "content": "准备完成"}}]}
    _, _, history = _parse_model_output(raw, "准备完成", reasoning_in_content=True)
    assert history["reasoning_content"] == "先检查余额"
