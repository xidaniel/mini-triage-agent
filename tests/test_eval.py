"""eval 和计价的离线测试，不调用 API。"""

import argparse
from types import SimpleNamespace

import pytest

from evals import run_eval
from evals.run_eval import Config, build_configs, evaluate, load_dataset, summarize
from triage.models import fallback_kwargs, request_cost
from triage.schema import TriageResult


def _fake_runner(answers: dict[str, str]):
    """根据日志里的关键字返回预设类别。"""

    def runner(log_text: str):
        for keyword, category in answers.items():
            if keyword in log_text:
                break
        else:
            raise RuntimeError("no answer")
        result = TriageResult(category=category, confidence=0.8, summary="s", evidence=[], suggested_next_step="n")
        return SimpleNamespace(result=result, input_tokens=100, output_tokens=10, cost_usd=0.01, steps=2,
                               cleared_input_tokens=5, compactions=1)

    return runner


def test_evaluate_and_summarize():
    samples = load_dataset()[:3]  # test_failure, dependency, infra
    runner = _fake_runner({"AssertionError": "test_failure", "ResolutionImpossible": "build_error"})
    results = evaluate(runner, samples)

    assert [r.correct for r in results] == [True, False, False]
    assert results[2].error is not None  # 第三条没有预设答案，runner 抛错

    s = summarize(results)
    assert s["correct"] == 1 and s["errors"] == 1
    assert abs(s["accuracy"] - 1 / 3) < 1e-9
    assert s["input_tokens"] == 200 and s["output_tokens"] == 20
    assert s["cost_usd"] == 0.02
    assert s["cleared_input_tokens"] == 10 and s["compactions"] == 2


def test_main_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_eval, "make_runner", lambda config: _fake_runner({"": "test_failure"}))
    assert run_eval.main(["--mode", "classify", "--models", "haiku", "--limit", "2"]) == 0
    text = next(tmp_path.glob("*.json")).read_text()
    assert '"classify/haiku/low"' in text and '"accuracy": 0.5' in text


def _args(**kw):
    defaults = {"sweep": False, "mode": "both", "models": "opus", "efforts": None, "context": "none"}
    return argparse.Namespace(**{**defaults, **kw})


def test_build_configs_defaults_and_grid():
    assert build_configs(_args()) == [Config("classify", "opus", "low"), Config("agent", "opus", "medium")]
    grid = build_configs(_args(mode="agent", models="opus,haiku", efforts="low,high"))
    assert [c.name for c in grid] == ["agent/opus/low", "agent/opus/high", "agent/haiku/low", "agent/haiku/high"]
    assert len(build_configs(_args(sweep=True))) == len(run_eval.SWEEP)
    with pytest.raises(SystemExit):
        build_configs(_args(models="gpt"))


def test_request_cost():
    assert request_cost("opus", 1_000_000, 100_000) == pytest.approx(4 + 2)
    assert request_cost("claude-sonnet-5-5", 1_000_000, 0) == pytest.approx(2)
    # Haiku 超过 10 万输入 token 的请求按长 prompt 价格
    assert request_cost("haiku", 100_000, 0) == pytest.approx(0.01)
    assert request_cost("haiku", 200_000, 0) == pytest.approx(0.10)


def test_haiku_has_no_fallback():
    assert fallback_kwargs("haiku") == {}
    assert fallback_kwargs("opus")["fallbacks"] == "default"


def test_context_strategies_only_multiply_agent_configs():
    configs = build_configs(_args(models="haiku", context="none,clear_tool_results"))
    assert [c.name for c in configs] == [
        "classify/haiku/low", "agent/haiku/medium", "agent/haiku/medium/clear_tool_results",
    ]
    with pytest.raises(SystemExit):
        build_configs(_args(context="magic"))
