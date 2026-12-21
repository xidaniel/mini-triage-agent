"""第 2 周：agent 循环。

和 classify.py 的区别：模型不再一次看完日志，而是反复
"思考 -> 调用工具 -> 看结果"，直到有把握后调用 submit_triage 提交结论。

    消息: 用户给出日志概况（多少行）
      -> 模型调用 get_log_tail / search_log / get_log_lines
      -> 我们执行工具，把结果作为 tool_result 发回去
      -> ...重复，最多 MAX_STEPS 轮
      -> 模型调用 submit_triage，参数就是 TriageResult，校验通过就结束

几个设计决定（面试时可以讲）：
  - 用一个"提交结论"的工具结束循环，而不是让模型最后输出一段 JSON 文本：
    结论和其他工具走同一条路，strict schema 保证格式，失败时能用 is_error 让模型改正。
  - 有 MAX_STEPS 上限和总超时 timeout_s，防止模型一直查下去，超了直接报错，不返回半成品。
    超时是整体截止时间：每次 API 请求只给剩余的时间（见 retry.py）。
  - 限流、5xx 和网络错误会在截止时间内退避重试；提交格式不合格会让模型改正，最多 MAX_INVALID_SUBMITS 次。
  - 工具出错不抛异常，而是作为 is_error 的 tool_result 交给模型，让它自己换个查法。
  - 每轮把模型的完整回复原样追加到 messages（包括 thinking 块），只追加不修改。
"""

import time
from dataclasses import dataclass, field

import anthropic
from pydantic import ValidationError

from triage.context import SummarizeSettings, cleared_stats, merge_kwargs, request_kwargs, summarize_history
from triage.models import DEFAULT_MODEL, fallback_kwargs, request_cost, resolve
from triage.retry import DeadlineExceeded, call_with_deadline
from triage.schema import TriageResult, strict_json_schema
from triage.tools import TOOLS, run_tool

DEFAULT_EFFORT = "medium"
MAX_STEPS = 10            # 最多几轮"模型回复 -> 执行工具"
DEFAULT_TIMEOUT_S = 120   # 整个 agent 运行的总时间上限
MAX_INVALID_SUBMITS = 2   # submit_triage 格式不合格时，最多让模型改几次

SYSTEM_PROMPT = """You are a CI failure triage agent.
You investigate the log of a failed CI job with the log tools, then decide why it failed.

The log is too long to read at once, so explore it:
- Start with get_log_tail; most failures print their error near the end.
- Use search_log to find errors elsewhere, then get_log_lines to read their context.
- Stop exploring as soon as you have enough evidence. Do not read the whole log.

Categories:
- test_failure: a test ran and failed because of the code change (assertion errors, wrong output).
- build_error: compilation, syntax, lint or type-check errors.
- dependency: package install failures, version conflicts, missing packages.
- infra: problems with the CI environment itself (network, runner, disk, permissions, timeouts).
- flaky: the failure looks random and is likely to pass on retry.
- unknown: the log does not contain enough information.

When you are done, call submit_triage exactly once with your conclusion.
Quote exact log lines in `evidence`. If you are unsure, lower `confidence` instead of guessing."""


def _submit_tool() -> dict:
    """把 TriageResult 变成一个工具定义，模型调用它就等于提交最终结论。"""
    schema = strict_json_schema()
    return {
        "name": "submit_triage",
        "description": "Submit your final triage conclusion. Call this once, after you have enough evidence.",
        "strict": True,
        "input_schema": schema,  # 去掉了 0<=confidence<=1 这类约束，提交后在本地校验
    }


ALL_TOOLS = TOOLS + [_submit_tool()]


class AgentError(RuntimeError):
    pass


class AgentStepLimit(AgentError):
    """到了最大轮数还没提交结论。"""


class AgentTimeout(AgentError):
    """超过了总时间上限。"""


@dataclass
class AgentRun:
    """一次 agent 运行的结果和过程，方便打印、调试和之后做 eval。"""

    result: TriageResult
    steps: int
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    context_strategy: str = "none"
    cleared_tool_uses: int = 0       # clear_tool_results 策略清掉的工具调用次数（各轮累加）
    cleared_input_tokens: int = 0    # 以及因此少发的输入 token
    compactions: int = 0             # summarize 策略做了几次摘要


def run_agent(
    log_text: str,
    client: anthropic.Anthropic | None = None,
    verbose: bool = False,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    max_steps: int = MAX_STEPS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    context_strategy: str = "none",
) -> AgentRun:
    client = client or anthropic.Anthropic()
    deadline = time.monotonic() + timeout_s
    n_lines = len(log_text.splitlines())
    task = f"A CI job failed. Its log has {n_lines} lines. Investigate it with the tools and submit your triage."
    messages: list[dict] = [{"role": "user", "content": task}]
    summarize = SummarizeSettings()
    compactions = 0
    tool_calls: list[tuple[str, dict]] = []
    input_tokens = output_tokens = 0
    cost = 0.0
    invalid_submits = 0
    cleared_uses = cleared_tokens = 0
    extra_kwargs = merge_kwargs(
        fallback_kwargs(model),                # 被安全策略拒绝时，服务端自动换模型重试
        request_kwargs(context_strategy),      # 上下文管理策略（见 context.py）
    )

    for step in range(1, max_steps + 1):
        try:
            response = call_with_deadline(
                client,
                lambda c: c.beta.messages.create(
                    model=resolve(model).id,
                    max_tokens=16000,
                    system=SYSTEM_PROMPT,
                    tools=ALL_TOOLS,
                    messages=messages,
                    output_config={"effort": effort},
                    **extra_kwargs,
                ),
                deadline,
            )
        except DeadlineExceeded as e:
            raise AgentTimeout(f"{timeout_s:g} 秒内没有完成（第 {step} 轮）") from e
        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        # 每次请求单独计价：Haiku 的长 prompt 价格按单次请求的输入长度判断
        cost += request_cost(model, response.usage.input_tokens, response.usage.output_tokens)
        uses, tokens = cleared_stats(response)
        cleared_uses += uses
        cleared_tokens += tokens
        if verbose and uses:
            print(f"[step {step}] 清理了 {uses} 个旧的工具结果，少发 {tokens:,} token")

        # 原样追加模型的回复（包括 thinking 块），之后的请求才能接上它的推理
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            raise AgentError(f"模型拒绝了这次请求: {response.stop_details}")
        if response.stop_reason == "max_tokens":
            raise AgentError("模型回复超过 max_tokens，被截断了。")

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            # 模型没调用工具就停了：提醒它用 submit_triage 提交
            messages.append({"role": "user", "content": "Please call submit_triage with your conclusion."})
            continue

        tool_results = []
        for block in tool_uses:
            tool_calls.append((block.name, block.input))
            if verbose:
                print(f"[step {step}] {block.name}({block.input})")

            if block.name == "submit_triage":
                try:
                    result = TriageResult.model_validate(block.input)
                except ValidationError as e:
                    invalid_submits += 1
                    if invalid_submits > MAX_INVALID_SUBMITS:
                        raise AgentError(f"submit_triage 连续 {invalid_submits} 次格式不合格: {e}") from e
                    # 把校验错误发回给模型，让它改正后重新提交
                    tool_results.append(_tool_result(block.id, f"Invalid triage, fix and resubmit: {e}", is_error=True))
                    continue
                return AgentRun(result, step, tool_calls, input_tokens, output_tokens, cost,
                                context_strategy, cleared_uses, cleared_tokens, compactions)

            output, is_error = run_tool(block.name, block.input, log_text)
            tool_results.append(_tool_result(block.id, output, is_error))

        # 同一轮的所有工具结果放在同一条 user 消息里
        messages.append({"role": "user", "content": tool_results})

        # summarize 策略：上一次请求的输入已经超过阈值，下一次请求之前先把历史压缩成摘要
        if context_strategy == "summarize" and response.usage.input_tokens >= summarize.trigger_input_tokens:
            try:
                compaction = summarize_history(client, messages, task, model, deadline, summarize)
            except DeadlineExceeded as e:
                raise AgentTimeout(f"{timeout_s:g} 秒内没有完成（摘要时）") from e
            messages = compaction.messages
            compactions += 1
            input_tokens += compaction.input_tokens
            output_tokens += compaction.output_tokens
            cost += compaction.cost_usd
            if verbose:
                print(f"[step {step}] 上下文达到 {response.usage.input_tokens:,} token，已压缩成摘要：\n{compaction.summary}\n")

    raise AgentStepLimit(f"{max_steps} 轮之后还没有提交结论。")


def _tool_result(tool_use_id: str, content: str, is_error: bool) -> dict:
    result = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        result["is_error"] = True
    return result
