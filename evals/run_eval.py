"""评估分类准确率，对比不同方式 (classify / agent)、模型和 effort。

    python -m evals.run_eval                                  # 默认：Opus，两种方式
    python -m evals.run_eval --mode agent --models opus,sonnet,haiku
    python -m evals.run_eval --mode agent --efforts low,medium
    python -m evals.run_eval --sweep                          # 预设的一组对比，约 3 到 5 美元
    python -m evals.run_eval --mode agent --models haiku --efforts low --context none,clear_tool_results,summarize
    python -m evals.run_eval --limit 2                        # 只跑前 2 条，调试用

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

from triage.context import STRATEGIES
from triage.models import EFFORTS, MODELS

ROOT = Path(__file__).parent.parent
DATASET = Path(__file__).parent / "dataset.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"

DEFAULT_EFFORT = {"classify": "low", "agent": "medium"}

# --sweep 预设：agent 在三个模型 × 两档 effort 上对比，classify 补上两个便宜模型
SWEEP = [
    *[("agent", m, e) for m in ("opus", "sonnet", "haiku") for e in ("low", "medium")],
    ("classify", "sonnet", "low"),
    ("classify", "haiku", "low"),
]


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
    cost_usd: float
    seconds: float
    steps: int | None = None       # 只有 agent 有
    cleared_input_tokens: int = 0  # 上下文策略清掉的输入 token（只有 agent 有）
    compactions: int = 0           # summarize 策略做了几次摘要（只有 agent 有）
    error: str | None = None       # 调用失败时的错误信息
    note: str | None = None        # 这条样本难在哪里（来自 dataset.jsonl）

    @property
    def correct(self) -> bool:
        return self.predicted == self.expected


@dataclass(frozen=True)
class Config:
    mode: str
    model: str
    effort: str
    context: str = "none"   # 上下文策略，只对 agent 有效

    @property
    def name(self) -> str:
        base = f"{self.mode}/{self.model}/{self.effort}"
        return base if self.context == "none" else f"{base}/{self.context}"


# runner 接收日志文本，返回 ClassifyRun 或 AgentRun
Runner = Callable[[str], object]


def make_runner(config: Config) -> Runner:
    if config.mode == "classify":
        from triage.classify import classify_log_run

        return lambda log_text: classify_log_run(log_text, model=config.model, effort=config.effort)

    from triage.agent import run_agent

    return lambda log_text: run_agent(log_text, model=config.model, effort=config.effort,
                                      context_strategy=config.context)


def evaluate(runner: Runner, samples: list[dict]) -> list[SampleResult]:
    results = []
    for sample in samples:
        log_text = (ROOT / sample["log"]).read_text(encoding="utf-8", errors="replace")
        start = time.monotonic()
        try:
            run = runner(log_text)
            r = SampleResult(sample["log"], sample["expected"], run.result.category.value, run.result.confidence,
                             run.input_tokens, run.output_tokens, run.cost_usd, time.monotonic() - start,
                             getattr(run, "steps", None), getattr(run, "cleared_input_tokens", 0),
                             getattr(run, "compactions", 0), note=sample.get("note"))
        except Exception as e:  # 一条失败不影响其他样本，记为错误
            r = SampleResult(sample["log"], sample["expected"], None, None, 0, 0, 0.0,
                             time.monotonic() - start, error=repr(e), note=sample.get("note"))
        results.append(r)
        mark = "✓" if r.correct else "✗"
        print(f"  {mark} {Path(r.log).name:<40} expected={r.expected:<13} got={r.predicted or 'ERROR'}")
    return results


def summarize(results: list[SampleResult]) -> dict:
    n = len(results)
    return {
        "samples": n,
        "correct": sum(r.correct for r in results),
        "accuracy": sum(r.correct for r in results) / n if n else 0.0,
        "errors": sum(r.error is not None for r in results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "cost_usd": round(sum(r.cost_usd for r in results), 4),
        "cleared_input_tokens": sum(r.cleared_input_tokens for r in results),
        "compactions": sum(r.compactions for r in results),
        "avg_seconds": round(sum(r.seconds for r in results) / n, 2) if n else 0.0,
    }


def build_configs(args) -> list[Config]:
    if args.sweep:
        return [Config(*c) for c in SWEEP]
    modes = ["classify", "agent"] if args.mode == "both" else [args.mode]
    models = args.models.split(",")
    for m in models:
        if m not in MODELS:
            raise SystemExit(f"Unknown model {m!r}. Choose from {', '.join(MODELS)}.")
    efforts = args.efforts.split(",") if args.efforts else None
    for e in efforts or []:
        if e not in EFFORTS:
            raise SystemExit(f"Unknown effort {e!r}. Choose from {', '.join(EFFORTS)}.")
    contexts = args.context.split(",")
    for c in contexts:
        if c not in STRATEGIES:
            raise SystemExit(f"Unknown context strategy {c!r}. Choose from {', '.join(STRATEGIES)}.")
    configs = []
    for mode in modes:
        for model in models:
            for effort in efforts or [DEFAULT_EFFORT[mode]]:
                # 上下文策略只对 agent 有意义；classify 只跑一次 none
                for context in (contexts if mode == "agent" else ["none"]):
                    config = Config(mode, model, effort, context)
                    if config not in configs:
                        configs.append(config)
    return configs


def print_table(report: dict) -> None:
    width = max(24, *(len(n) + 2 for n in report))
    print(f"\n{'config':<{width}}{'accuracy':>11}{'errors':>8}{'in tok':>11}{'out tok':>10}"
          f"{'cleared':>10}{'compact':>9}{'cost $':>9}{'avg s':>8}")
    for name, data in report.items():
        s = data["summary"]
        print(f"{name:<{width}}{s['correct']:>4}/{s['samples']:<2} {s['accuracy']:>4.0%}{s['errors']:>7}"
              f"{s['input_tokens']:>11,}{s['output_tokens']:>10,}{s['cleared_input_tokens']:>10,}{s['compactions']:>9}"
              f"{s['cost_usd']:>9.4f}{s['avg_seconds']:>8}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run_eval")
    parser.add_argument("--mode", choices=["classify", "agent", "both"], default="both")
    parser.add_argument("--models", default="opus", help=f"逗号分隔: {','.join(MODELS)}")
    parser.add_argument("--efforts", help=f"逗号分隔: {','.join(EFFORTS)}。默认 classify=low, agent=medium")
    parser.add_argument("--context", default="none", help=f"agent 的上下文策略，逗号分隔: {','.join(STRATEGIES)}")
    parser.add_argument("--sweep", action="store_true", help="跑预设的模型 × effort 对比")
    parser.add_argument("--limit", type=int, help="只跑前 N 条样本")
    args = parser.parse_args(argv)

    samples = load_dataset()[: args.limit]
    configs = build_configs(args)

    report = {}
    for config in configs:
        print(f"\n== {config.name} ({len(samples)} 条样本) ==")
        results = evaluate(make_runner(config), samples)
        report[config.name] = {"config": asdict(config), "summary": summarize(results),
                               "results": [asdict(r) for r in results]}

    print_table(report)

    for name, data in report.items():
        for r in data["results"]:
            if r["predicted"] != r["expected"]:
                why = r["error"] or f"predicted {r['predicted']}"
                print(f"[{name}] 分错: {r['log']} (expected {r['expected']}, {why})")
                if r["note"]:
                    print(f"         难点: {r['note']}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n结果已保存到 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
