"""单次调用分类的离线测试：结构化输出、截断和校验失败时的重试。"""

import json

import pytest
from helpers import GOOD_TRIAGE, LOG, error, fake_client, message, text

from triage import retry
from triage.classify import ClassifyError, classify_log_run


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(retry.time, "sleep", lambda s: None)


def _answer(triage: dict) -> dict:
    return message([text(json.dumps(triage))], "end_turn")


def test_success_on_first_try():
    client, requests = fake_client([_answer(GOOD_TRIAGE)])
    run = classify_log_run(LOG, client=client)
    assert run.result.category.value == "test_failure" and run.attempts == 1
    fmt = requests[0]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "maximum" not in json.dumps(fmt)


def test_truncated_output_is_retried_with_more_tokens():
    truncated = message([text('{"category": "test_fail')], "max_tokens")
    client, requests = fake_client([truncated, _answer(GOOD_TRIAGE)])
    run = classify_log_run(LOG, client=client)
    assert run.attempts == 2
    assert [r["max_tokens"] for r in requests] == [4096, 8192]
    assert run.input_tokens == 20  # 两次调用的 token 都计入


def test_invalid_confidence_is_retried():
    client, requests = fake_client([_answer({**GOOD_TRIAGE, "confidence": 3}), _answer(GOOD_TRIAGE)])
    run = classify_log_run(LOG, client=client)
    assert run.attempts == 2 and run.result.confidence == 0.9


def test_gives_up_after_max_retries():
    bad = _answer({**GOOD_TRIAGE, "confidence": 3})
    client, requests = fake_client([bad] * 3)
    with pytest.raises(ClassifyError, match="本地校验失败"):
        classify_log_run(LOG, client=client, max_output_retries=2)
    assert len(requests) == 3


def test_refusal_is_not_retried():
    client, requests = fake_client([message([], "refusal")])
    with pytest.raises(ClassifyError, match="拒绝"):
        classify_log_run(LOG, client=client)
    assert len(requests) == 1


def test_server_error_is_retried_then_succeeds():
    client, requests = fake_client([error(500), _answer(GOOD_TRIAGE)])
    assert classify_log_run(LOG, client=client).attempts == 1  # 传输层重试不算输出重试
    assert len(requests) == 2


def test_timeout():
    client, requests = fake_client([_answer(GOOD_TRIAGE)])
    with pytest.raises(ClassifyError, match="秒内没有完成"):
        classify_log_run(LOG, client=client, timeout_s=0)
    assert requests == []
