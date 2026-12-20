"""测试用的假 API：按顺序返回预设响应，不调用真实 API。"""

import json

import anthropic
import httpx2

LOG = "setup ok\ninstalling\nE   AssertionError: assert -40.0 == 0.0\n1 failed, 15 passed"

GOOD_TRIAGE = {
    "category": "test_failure",
    "confidence": 0.9,
    "summary": "A pricing test fails.",
    "evidence": ["E   AssertionError: assert -40.0 == 0.0"],
    "suggested_next_step": "Fix apply_discount.",
}


def message(content: list[dict], stop_reason: str) -> dict:
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def tool_use(id_: str, name: str, input_: dict) -> dict:
    return {"type": "tool_use", "id": id_, "name": name, "input": input_}


def text(t: str) -> dict:
    return {"type": "text", "text": t}


def error(status: int) -> tuple[int, dict]:
    """一个 HTTP 错误响应，比如 error(529) 表示服务过载。"""
    return status, {"type": "error", "error": {"type": "api_error", "message": f"status {status}"}}


def fake_client(responses: list):
    """responses 里每一项是：消息 dict、error(status)，或一个要抛出的异常（模拟网络问题）。

    返回 (client, requests)，requests 记录每次请求的 JSON body。
    """
    requests: list[dict] = []

    def handler(request):
        requests.append(json.loads(request.content))
        item = responses[len(requests) - 1]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, tuple):
            return httpx2.Response(item[0], json=item[1])
        return httpx2.Response(200, json=item)

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    return client, requests
