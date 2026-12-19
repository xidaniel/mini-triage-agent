"""第 1 周：最小可运行例子。读一条日志 -> 调一次模型 -> 输出结构化分类。

这里还不是 agent：只有一次模型调用，没有工具，没有循环。
agent 的部分在 agent.py 和 tools.py，由你来写。
"""

from dataclasses import dataclass

import anthropic

from triage.models import DEFAULT_MODEL, fallback_kwargs, request_cost, resolve
from triage.schema import TriageResult

DEFAULT_EFFORT = "low"  # 分类任务不需要深度思考，省钱省时间

SYSTEM_PROMPT = """You are a CI failure triage assistant.
You read the log of a failed CI job and decide why it failed.

Categories:
- test_failure: a test ran and failed because of the code change (assertion errors, wrong output).
- build_error: compilation, syntax, lint or type-check errors.
- dependency: package install failures, version conflicts, missing packages.
- infra: problems with the CI environment itself (network, runner, disk, permissions, timeouts).
- flaky: the failure looks random and is likely to pass on retry.
- unknown: the log does not contain enough information.

Quote the exact log lines that support your decision in `evidence`.
If you are unsure, lower `confidence` instead of guessing."""

# 很大的日志会花更多 token。这里只提醒，不截断，避免丢掉关键信息。
LARGE_LOG_CHARS = 200_000


@dataclass
class ClassifyRun:
    """单次调用的结果和 token 用量，eval 用它和 agent 对比成本。"""

    result: TriageResult
    input_tokens: int
    output_tokens: int
    cost_usd: float


def classify_log(log_text: str, client: anthropic.Anthropic | None = None) -> TriageResult:
    """把一整段 CI 日志交给模型，返回校验过的 TriageResult。"""
    return classify_log_run(log_text, client).result


def classify_log_run(
    log_text: str,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
) -> ClassifyRun:
    client = client or anthropic.Anthropic()  # 从环境变量 ANTHROPIC_API_KEY 读 key

    if len(log_text) > LARGE_LOG_CHARS:
        print(f"[warn] 日志有 {len(log_text):,} 个字符，这次调用会比较贵。")

    response = client.beta.messages.parse(
        model=resolve(model).id,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Here is the CI log:\n\n<log>\n{log_text}\n</log>",
            }
        ],
        output_format=TriageResult,      # 结构化输出：返回值一定符合 TriageResult
        output_config={"effort": effort},
        **fallback_kwargs(model),        # 被安全策略拒绝时，服务端自动换模型重试
    )

    if response.stop_reason == "refusal":
        raise RuntimeError(f"模型拒绝了这次请求: {response.stop_details}")
    if response.parsed_output is None:
        raise RuntimeError(f"没有拿到结构化结果，stop_reason={response.stop_reason}")
    usage = response.usage
    return ClassifyRun(
        response.parsed_output, usage.input_tokens, usage.output_tokens,
        request_cost(model, usage.input_tokens, usage.output_tokens),
    )
