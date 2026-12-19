"""agent 循环的离线测试：用假的 HTTP 响应模拟模型，不调用真实 API。"""

import json

import anthropic
import httpx2
import pytest

from triage.agent import MAX_STEPS, AgentError, run_agent

LOG = "setup ok\ninstalling\nE   AssertionError: assert -40.0 == 0.0\n1 failed, 15 passed"

GOOD_TRIAGE = {
    "category": "test_failure",
    "confidence": 0.9,
    "summary": "A pricing test fails.",
    "evidence": ["E   AssertionError: assert -40.0 == 0.0"],
    "suggested_next_step": "Fix apply_discount.",
}


def _message(content: list[dict], stop_reason: str) -> dict:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _tool_use(id_: str, name: str, input_: dict) -> dict:
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def _fake_client(responses: list[dict]):
    """按顺序返回预设的响应，并记录每次请求的内容。"""
    requests: list[dict] = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json=responses[len(requests) - 1])

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return client, requests


def test_agent_uses_tool_then_submits():
    client, requests = _fake_client([
        _message([_tool_use("t1", "get_log_tail", {"n_lines": 2})], "tool_use"),
        _message([_tool_use("t2", "submit_triage", GOOD_TRIAGE)], "tool_use"),
    ])

    run = run_agent(LOG, client=client)

    assert run.result.category.value == "test_failure"
    assert run.steps == 2
    assert [name for name, _ in run.tool_calls] == ["get_log_tail", "submit_triage"]
    assert run.input_tokens == 20
    # 第二次请求里应该带着工具结果，内容是日志最后两行
    tool_result = requests[1]["messages"][-1]["content"][0]
    assert tool_result["tool_use_id"] == "t1"
    assert "AssertionError" in tool_result["content"] and "is_error" not in tool_result
    # 请求里带了所有工具，包括 submit_triage
    assert {t["name"] for t in requests[0]["tools"]} == {"get_log_tail", "search_log", "get_log_lines", "submit_triage"}


def test_tool_error_is_sent_back_to_model():
    client, requests = _fake_client([
        _message([_tool_use("t1", "search_log", {"pattern": "(", "ignore_case": True})], "tool_use"),
        _message([_tool_use("t2", "submit_triage", GOOD_TRIAGE)], "tool_use"),
    ])
    run_agent(LOG, client=client)
    assert requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_invalid_submit_is_rejected_and_model_can_retry():
    bad = {**GOOD_TRIAGE, "category": "not_a_category"}
    client, requests = _fake_client([
        _message([_tool_use("t1", "submit_triage", bad)], "tool_use"),
        _message([_tool_use("t2", "submit_triage", GOOD_TRIAGE)], "tool_use"),
    ])
    run = run_agent(LOG, client=client)
    assert run.steps == 2
    assert requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_text_only_reply_gets_a_nudge():
    client, requests = _fake_client([
        _message([{"type": "text", "text": "I think it's a test failure."}], "end_turn"),
        _message([_tool_use("t1", "submit_triage", GOOD_TRIAGE)], "tool_use"),
    ])
    run_agent(LOG, client=client)
    assert "submit_triage" in requests[1]["messages"][-1]["content"]


def test_stops_after_max_steps():
    looping = _message([_tool_use("t", "get_log_tail", {"n_lines": 1})], "tool_use")
    client, requests = _fake_client([looping] * MAX_STEPS)
    with pytest.raises(AgentError):
        run_agent(LOG, client=client)
    assert len(requests) == MAX_STEPS


def test_refusal_raises():
    client, _ = _fake_client([_message([], "refusal")])
    with pytest.raises(AgentError):
        run_agent(LOG, client=client)


def test_model_and_effort_are_passed_through():
    client, requests = _fake_client([_message([_tool_use("t1", "submit_triage", GOOD_TRIAGE)], "tool_use")])
    run = run_agent(LOG, client=client, model="haiku", effort="low")
    body = requests[0]
    assert body["model"] == "claude-haiku-5-5"
    assert body["output_config"] == {"effort": "low"}
    assert "fallbacks" not in body  # Haiku 不支持服务端 fallback
    assert run.cost_usd == pytest.approx(10 / 1e6 * 0.10 + 5 / 1e6 * 0.50)


def test_default_model_uses_fallback():
    client, requests = _fake_client([_message([_tool_use("t1", "submit_triage", GOOD_TRIAGE)], "tool_use")])
    run_agent(LOG, client=client)
    assert requests[0]["model"] == "claude-opus-5-5" and requests[0]["fallbacks"] == "default"
