"""第 1 周：最小可运行例子。读一条日志 -> 调一次模型 -> 输出结构化分类。

这里还不是 agent：只有一次模型调用，没有工具，没有循环。
agent 的部分在 agent.py 和 tools.py，由你来写。
"""

import time
from dataclasses import dataclass

import anthropic
from pydantic import ValidationError

from triage.models import DEFAULT_MODEL, fallback_kwargs, request_cost, resolve
from triage.retry import DeadlineExceeded, call_with_deadline
from triage.schema import TriageResult, strict_json_schema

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

DEFAULT_TIMEOUT_S = 120
MAX_OUTPUT_RETRIES = 2   # 结构化输出不合格（被截断、校验失败）时最多重试几次


class ClassifyError(RuntimeError):
    pass


@dataclass
class ClassifyRun:
    """单次调用的结果和 token 用量，eval 用它和 agent 对比成本。"""

    result: TriageResult
    input_tokens: int
    output_tokens: int
    cost_usd: float
    attempts: int = 1   # 一共调用了几次模型（1 表示没有重试）


def classify_log(log_text: str, client: anthropic.Anthropic | None = None) -> TriageResult:
    """把一整段 CI 日志交给模型，返回校验过的 TriageResult。"""
    return classify_log_run(log_text, client).result


def classify_log_run(
    log_text: str,
    client: anthropic.Anthropic | None = None,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_output_retries: int = MAX_OUTPUT_RETRIES,
) -> ClassifyRun:
    """单次调用分类，带两层重试：
      - 传输层：限流、5xx、网络错误，在截止时间内退避重试（retry.py）
      - 输出层：结果被 max_tokens 截断，或没通过本地校验（比如 confidence 不在 0 到 1），
        重新调用模型；截断时把 max_tokens 翻倍
    模型拒绝 (refusal) 不重试：同样的输入重试大概率还是拒绝。
    """
    client = client or anthropic.Anthropic()  # 从环境变量 ANTHROPIC_API_KEY 读 key
    deadline = time.monotonic() + timeout_s

    if len(log_text) > LARGE_LOG_CHARS:
        print(f"[warn] 日志有 {len(log_text):,} 个字符，这次调用会比较贵。")

    max_tokens = 4096
    input_tokens = output_tokens = 0
    cost = 0.0
    last_problem = ""

    for attempt in range(1, max_output_retries + 2):
        def call(c: anthropic.Anthropic):
            return c.beta.messages.create(
                model=resolve(model).id,
                max_tokens=max_tokens,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": f"Here is the CI log:\n\n<log>\n{log_text}\n</log>",
                    }
                ],
                # 结构化输出：返回的文本一定是符合这个 schema 的 JSON（除非被 max_tokens 截断）
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": strict_json_schema()}},
                **fallback_kwargs(model),        # 被安全策略拒绝时，服务端自动换模型重试
            )

        try:
            response = call_with_deadline(client, call, deadline)
        except DeadlineExceeded as e:
            raise ClassifyError(f"{timeout_s:g} 秒内没有完成") from e

        usage = response.usage
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        cost += request_cost(model, usage.input_tokens, usage.output_tokens)

        if response.stop_reason == "refusal":
            raise ClassifyError(f"模型拒绝了这次请求: {response.stop_details}")
        if response.stop_reason == "max_tokens":
            last_problem = f"输出在 max_tokens={max_tokens} 处被截断"
            max_tokens *= 2
            continue

        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            # 本地校验：JSON 格式，以及 schema 里去掉的约束（比如 0 <= confidence <= 1）
            result = TriageResult.model_validate_json(text)
        except ValidationError as e:
            last_problem = f"本地校验失败: {e.errors()[0]['msg']}"
            continue
        return ClassifyRun(result, input_tokens, output_tokens, cost, attempts=attempt)

    raise ClassifyError(f"重试 {max_output_retries} 次后仍然失败：{last_problem}")
