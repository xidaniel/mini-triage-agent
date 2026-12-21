"""agent 循环的离线测试：用假的 HTTP 响应模拟模型，不调用真实 API。"""

import httpx2
import pytest
from helpers import GOOD_TRIAGE, LOG, error, fake_client, message, tool_use

from triage import retry
from triage.agent import MAX_INVALID_SUBMITS, MAX_STEPS, AgentError, AgentStepLimit, AgentTimeout, run_agent

_message, _tool_use, _fake_client = message, tool_use, fake_client


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """重试的退避等待在测试里不真的睡。"""
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)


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
    with pytest.raises(AgentStepLimit):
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


SUBMIT = _message([_tool_use("s", "submit_triage", GOOD_TRIAGE)], "tool_use")
LOOP = _message([_tool_use("t", "get_log_tail", {"n_lines": 1})], "tool_use")


def test_max_steps_is_configurable():
    client, requests = _fake_client([LOOP] * 3)
    with pytest.raises(AgentStepLimit):
        run_agent(LOG, client=client, max_steps=3)
    assert len(requests) == 3


def test_timeout_before_any_request():
    client, requests = _fake_client([SUBMIT])
    with pytest.raises(AgentTimeout):
        run_agent(LOG, client=client, timeout_s=0)
    assert requests == []


def test_request_timeout_becomes_agent_timeout():
    client, requests = _fake_client([httpx2.ReadTimeout("slow")])
    with pytest.raises(AgentTimeout):
        run_agent(LOG, client=client)
    assert len(requests) == 1  # 超时不重试：截止时间已经到了


def test_overloaded_and_rate_limited_are_retried():
    client, requests = _fake_client([error(529), error(429), SUBMIT])
    run = run_agent(LOG, client=client)
    assert run.steps == 1 and len(requests) == 3


def test_bad_request_is_not_retried():
    client, requests = _fake_client([error(400)])
    with pytest.raises(Exception) as exc:
        run_agent(LOG, client=client)
    assert type(exc.value).__name__ == "BadRequestError" and len(requests) == 1


def test_out_of_range_confidence_is_sent_back():
    bad = {**GOOD_TRIAGE, "confidence": 1.5}
    client, requests = _fake_client([_message([_tool_use("b", "submit_triage", bad)], "tool_use"), SUBMIT])
    run = run_agent(LOG, client=client)
    result = requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "less than or equal to 1" in result["content"]
    assert run.result.confidence == 0.9


def test_too_many_invalid_submits_gives_up():
    bad = _message([_tool_use("b", "submit_triage", {**GOOD_TRIAGE, "confidence": 7})], "tool_use")
    client, requests = _fake_client([bad] * (MAX_INVALID_SUBMITS + 1))
    with pytest.raises(AgentError, match="格式不合格"):
        run_agent(LOG, client=client)
    assert len(requests) == MAX_INVALID_SUBMITS + 1


def test_submit_tool_schema_has_no_numeric_constraints():
    client, requests = _fake_client([SUBMIT])
    run_agent(LOG, client=client)
    submit = next(t for t in requests[0]["tools"] if t["name"] == "submit_triage")
    assert "maximum" not in str(submit) and submit["strict"] is True


def test_clear_tool_results_sends_context_management_and_counts_clears():
    cleared = {**SUBMIT, "context_management": {"applied_edits": [
        {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 2, "cleared_input_tokens": 9000}]}}
    client, requests = _fake_client([LOOP, cleared])
    run = run_agent(LOG, client=client, context_strategy="clear_tool_results")
    body = requests[0]
    edit = body["context_management"]["edits"][0]
    assert edit["type"] == "clear_tool_uses_20250919" and edit["exclude_tools"] == ["submit_triage"]
    assert (run.cleared_tool_uses, run.cleared_input_tokens) == (2, 9000)
    # 本地的 messages 没有被改：第二次请求里仍然带着第一次工具调用的完整结果
    assert "Last 1 of 4 lines" in requests[1]["messages"][2]["content"][0]["content"]


def test_default_strategy_sends_no_context_management():
    client, requests = _fake_client([SUBMIT])
    run = run_agent(LOG, client=client)
    assert "context_management" not in requests[0] and run.cleared_input_tokens == 0


def test_unknown_context_strategy():
    client, _ = _fake_client([SUBMIT])
    with pytest.raises(ValueError):
        run_agent(LOG, client=client, context_strategy="magic")


def _big(msg: dict, input_tokens: int) -> dict:
    return {**msg, "usage": {"input_tokens": input_tokens, "output_tokens": 5}}


def test_summarize_replaces_history_with_summary_when_over_threshold():
    summary = _message([{"type": "text", "text": "Read the last line; nothing found yet."}], "end_turn")
    client, requests = _fake_client([_big(LOOP, 20_000), summary, SUBMIT])
    run = run_agent(LOG, client=client, context_strategy="summarize")

    assert run.compactions == 1 and run.steps == 2
    summarizer_request, after = requests[1], requests[2]
    # 摘要请求：一条纯文本的 transcript，不带工具
    assert "tools" not in summarizer_request
    assert "[tool call] get_log_tail" in summarizer_request["messages"][0]["content"]
    # 压缩后的历史只有一条 user 消息：任务 + 摘要 + 最近一轮工具结果原文，没有任何旧的 tool_use / thinking
    assert len(after["messages"]) == 1
    text = after["messages"][0]["content"]
    assert "Read the last line; nothing found yet." in text and "Last 1 of 4 lines" in text
    # 摘要那次调用的 token 也计入总量
    assert run.input_tokens == 20_000 + 10 + 10


def test_summarize_not_triggered_below_threshold():
    client, requests = _fake_client([LOOP, SUBMIT])
    run = run_agent(LOG, client=client, context_strategy="summarize")
    assert run.compactions == 0 and len(requests) == 2 and len(requests[1]["messages"]) == 3


def test_summarize_sends_no_context_management():
    client, requests = _fake_client([SUBMIT])
    run_agent(LOG, client=client, context_strategy="summarize")
    assert "context_management" not in requests[0]
