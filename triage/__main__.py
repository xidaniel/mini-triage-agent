"""命令行入口:

    python -m triage samples/logs/pytest_assertion.log           # 单次调用分类
    python -m triage --agent samples/logs/pytest_assertion.log   # agent：用工具查看日志
    python -m triage --agent --model haiku --effort low <log>     # 换模型和 effort
    python -m triage --agent --max-steps 1 <log>                  # 试一下最大步数限制
    python -m triage --agent --timeout 2 <log>                    # 试一下超时
    python -m triage --agent --context clear_tool_results <log>   # 清理旧的工具结果
    python -m triage --agent --context summarize <log>            # 超过阈值自动摘要
"""

import argparse
import os
import sys
from pathlib import Path

import anthropic

from triage.agent import MAX_STEPS, AgentError, run_agent
from triage.classify import ClassifyError, classify_log_run
from triage.context import STRATEGIES
from triage.models import EFFORTS, MODELS


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m triage")
    parser.add_argument("log_file", help="CI 日志文件路径")
    parser.add_argument("--agent", action="store_true", help="用 agent 循环，而不是单次调用")
    parser.add_argument("--model", choices=list(MODELS), default="opus")
    parser.add_argument("--effort", choices=EFFORTS, help="默认：单次调用 low，agent medium")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="agent 最多几轮")
    parser.add_argument("--timeout", type=float, default=120, help="总时间上限（秒）")
    parser.add_argument("--context", choices=STRATEGIES, default="none", help="agent 的上下文策略")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("没找到 ANTHROPIC_API_KEY。在 Codespaces 里把它加成 secret，然后重建 codespace（见 README）。")
        return 1

    log_text = Path(args.log_file).read_text(encoding="utf-8", errors="replace")

    try:
        if args.agent:
            run = run_agent(log_text, verbose=True, model=args.model, effort=args.effort or "medium",
                            max_steps=args.max_steps, timeout_s=args.timeout, context_strategy=args.context)
            if run.compactions:
                print(f"\n上下文摘要：共压缩 {run.compactions} 次")
            if run.cleared_input_tokens:
                print(f"\n上下文清理：共清掉 {run.cleared_tool_uses} 个旧的工具结果，少发 {run.cleared_input_tokens:,} 输入 token")
            print(f"\n{run.steps} 轮，{len(run.tool_calls)} 次工具调用，", end="")
        else:
            run = classify_log_run(log_text, model=args.model, effort=args.effort or "low", timeout_s=args.timeout)
            if run.attempts > 1:
                print(f"（结构化输出重试了 {run.attempts - 1} 次）")
        print(f"{run.input_tokens:,} 输入 token / {run.output_tokens:,} 输出 token，约 ${run.cost_usd:.4f}\n")
        result = run.result
    except anthropic.AuthenticationError:
        print("API key 无效或没设置。检查 Codespaces secret 里的 ANTHROPIC_API_KEY。")
        return 1
    except anthropic.APIConnectionError:
        print("连不上 Claude API，检查网络。")
        return 1
    except AgentError as e:
        print(f"agent 失败 ({type(e).__name__}): {e}")
        return 1
    except ClassifyError as e:
        print(f"分类失败: {e}")
        return 1

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
