"""命令行入口:

    python -m triage samples/logs/pytest_assertion.log           # 单次调用分类
    python -m triage --agent samples/logs/pytest_assertion.log   # agent：用工具查看日志
"""

import argparse
import os
import sys
from pathlib import Path

import anthropic

from triage.agent import AgentError, run_agent
from triage.classify import classify_log


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m triage")
    parser.add_argument("log_file", help="CI 日志文件路径")
    parser.add_argument("--agent", action="store_true", help="用 agent 循环，而不是单次调用")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("没找到 ANTHROPIC_API_KEY。在 Codespaces 里把它加成 secret，然后重建 codespace（见 README）。")
        return 1

    log_text = Path(args.log_file).read_text(encoding="utf-8", errors="replace")

    try:
        if args.agent:
            run = run_agent(log_text, verbose=True)
            print(f"\n{run.steps} 轮，{len(run.tool_calls)} 次工具调用，"
                  f"{run.input_tokens:,} 输入 token / {run.output_tokens:,} 输出 token\n")
            result = run.result
        else:
            result = classify_log(log_text)
    except anthropic.AuthenticationError:
        print("API key 无效或没设置。检查 Codespaces secret 里的 ANTHROPIC_API_KEY。")
        return 1
    except anthropic.APIConnectionError:
        print("连不上 Claude API，检查网络。")
        return 1
    except AgentError as e:
        print(f"agent 失败: {e}")
        return 1

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
