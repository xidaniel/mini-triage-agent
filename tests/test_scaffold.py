"""不调用 API 的小测试，确认环境和数据都没问题。运行: pytest"""

from pathlib import Path

from evals.run_eval import load_dataset
from triage.schema import Category, TriageResult

ROOT = Path(__file__).parent.parent


def test_dataset_logs_exist_and_labels_are_valid():
    for sample in load_dataset():
        assert (ROOT / sample["log"]).exists(), sample["log"]
        Category(sample["expected"])  # 标签必须是合法类别


def test_triage_result_validates():
    result = TriageResult(
        category="infra",
        confidence=0.9,
        summary="Docker Hub 超时",
        evidence=["dial tcp ... i/o timeout"],
        suggested_next_step="重跑 job",
    )
    assert result.category is Category.INFRA


def test_dataset_covers_every_category():
    labels = {s["expected"] for s in load_dataset()}
    assert labels == {c.value for c in Category}
