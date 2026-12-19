"""第 3 周：评估分类准确率，对比单次调用 (classify) 和 agent。

    python -m evals.run_eval                     # 两种方式都跑
    python -m evals.run_eval --mode agent        # 只跑 agent
    python -m evals.run_eval --limit 2           # 只跑前 2 条，调试用

每条样本会调用 API，产生费用。结果会存到 evals/results/<时间>.json，方便对比不同版本。

evals/dataset.jsonl 每行一条带标准答案的样本:
    {"log": "samples/logs/xxx.log", "expected": "test_failure", "note": "这条难在哪里（可选）"}

难样本由 samples/generate_hard_samples.py 生成。
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATASET = Path(__file__).parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"

# Claude Opus 5.5 的价格（美元 / 百万 token），用来估算成本
PRICE_INPUT_PER_MTOK = 4.0
PRICE_OUTPUT_PER_MTOK = 20.0


def load_dataset() -> list[dict]:
    return [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]


@dataclass
class SampleResult:
    log: str
    expected: str
    predicted: str | None
    confidence: float | None
    input_tokens: int
    output_tokens: int
    seconds: float
    steps: int | None = None       # 只有 agent 有
    error: str | None = None       # 调用失败时的错误信息
    note: str | None = None        # 这条样本难在哪里（来自 dataset.jsonl）

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


# 一个 runner 接收日志文本，返回 (TriageResult, input_tokens, output_tokens, steps)
Runner = Callable[[str], tuple]


def _classify_runner(log_text: str) -> tuple:
    from triage.classify import classify_log_run

    run = classify_log_run(log_text)
    return run.result, run.input_tokens, run.output_tokens, None


def _agent_runner(log_text: str) -> tuple:
    from triage.agent import run_agent

    run = run_agent(log_text)
    return run.result, run.input_tokens, run.output_tokens, run.steps


RUNNERS: dict[str, Runner] = {"classify": _classify_runner, "agent": _agent_runner}


def evaluate(runner: Runner, samples: list[dict]) -> list[SampleResult]:
    results = []
    for sample in samples:
        log_text = (ROOT / sample["log"]).read_text(encoding="utf-8", errors="replace")
        start = time.monotonic()
        try:
            result, in_tok, out_tok, steps = runner(log_text)
            results.append(SampleResult(
                sample["log"], sample["expected"], result.category.value, result.confidence,
                in_tok, out_tok, time.monotonic() - start, steps, note=sample.get("note"),
            ))
        except Exception as e:  # 一条失败不影响其他样本，记为错误
            results.append(SampleResult(
                sample["log"], sample["expected"], None, None, 0, 0, time.monotonic() - start, error=repr(e),
                note=sample.get("note"),
            ))
        r = results[-1]
        mark = "✓" if r.correct else "✗"
        print(f"  {mark} {Path(r.log).name:<32} expected={r.expected:<13} got={r.predicted or 'ERROR'}")
    return results


def summarize(results: list[SampleResult]) -> dict:
    n = len(results)
    in_tok = sum(r.input_tokens for r in results)
    out_tok = sum(r.output_tokens for r in results)
    cost = in_tok / 1e6 * PRICE_INPUT_PER_MTOK + out_tok / 1e6 * PRICE_OUTPUT_PER_MTOK
    return {
        "samples": n,
        "correct": sum(r.correct for r in results),
        "accuracy": sum(r.correct for r in results) / n if n else 0.0,
        "errors": sum(r.error is not None for r in results),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_usd": round(cost, 4),
        "avg_seconds": round(sum(r.seconds for r in results) / n, 2) if n else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run_eval")
    parser.add_argument("--mode", choices=["classify", "agent", "both"], default="both")
    parser.add_argument("--limit", type=int, help="只跑前 N 条样本")
    args = parser.parse_args(argv)

    samples = load_dataset()[: args.limit]
    modes = ["classify", "agent"] if args.mode == "both" else [args.mode]

    report = {}
    for mode in modes:
        print(f"\n== {mode} ({len(samples)} 条样本) ==")
        results = evaluate(RUNNERS[mode], samples)
        report[mode] = {"summary": summarize(results), "results": [asdict(r) for r in results]}

    print(f"\n{'mode':<10}{'accuracy':>10}{'errors':>8}{'in tok':>10}{'out tok':>10}{'cost $':>9}{'avg s':>8}")
    for mode, data in report.items():
        s = data["summary"]
        print(f"{mode:<10}{s['correct']:>4}/{s['samples']:<2} {s['accuracy']:>4.0%}{s['errors']:>7}"
              f"{s['input_tokens']:>10,}{s['output_tokens']:>10,}{s['cost_usd']:>9.4f}{s['avg_seconds']:>8}")

    for mode, data in report.items():
        wrong = [r for r in data["results"] if r["predicted"] != r["expected"]]
        for r in wrong:
            why = r["error"] or f"predicted {r['predicted']}"
            print(f"[{mode}] 分错: {r['log']} (expected {r['expected']}, {why})")
            if r["note"]:
                print(f"         难点: {r['note']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n结果已保存到 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
