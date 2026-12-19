"""eval 的离线测试：用假的 runner，不调用 API。"""

from evals import run_eval
from evals.run_eval import evaluate, load_dataset, summarize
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
        return result, 100, 10, 2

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
    assert s["cost_usd"] == round(200 / 1e6 * 4 + 20 / 1e6 * 20, 4)


def test_main_writes_results(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS_DIR", tmp_path)
    monkeypatch.setitem(run_eval.RUNNERS, "classify", _fake_runner({"": "test_failure"}))
    assert run_eval.main(["--mode", "classify", "--limit", "2"]) == 0
    files = list(tmp_path.glob("*.json"))
    assert len(files) == 1 and '"accuracy": 0.5' in files[0].read_text()
