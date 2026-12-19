"""命令行入口:  python -m triage samples/logs/pytest_assertion.log"""

import os
import sys
from pathlib import Path

import anthropic

from triage.classify import classify_log


def main() -> int:
    if len(sys.argv) != 2:
        print("用法: python -m triage <日志文件路径>")
        return 2

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("没找到 ANTHROPIC_API_KEY。在 Codespaces 里把它加成 secret，然后重建 codespace（见 README）。")
        return 1

    log_text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")

    try:
        result = classify_log(log_text)
    except anthropic.AuthenticationError:
        print("API key 无效或没设置。检查 Codespaces secret 里的 ANTHROPIC_API_KEY。")
        return 1
    except anthropic.APIConnectionError:
        print("连不上 Claude API，检查网络。")
        return 1

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
