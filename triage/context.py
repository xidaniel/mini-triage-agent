"""上下文管理策略：agent 的对话历史越来越长时怎么处理。

agent 每一轮都要把完整的 messages 重新发给模型，包括之前每次工具调用返回的日志片段。
轮数一多，就会更贵、更慢，模型也更容易漏掉中间的信息。

可选策略（eval 里用 --context 对比）：
  - none                不处理，历史原样发送（基线）
  - clear_tool_results  清理旧的工具结果：输入超过阈值后，只保留最近几次工具调用的结果，
                        更早的结果换成占位（服务端 context editing）
  - summarize           自动摘要：输入超过阈值后，单独调一次模型把目前为止的调查总结成一段话，
                        用"任务 + 摘要 + 最近一轮工具结果原文"替换整个历史（客户端）

为什么用服务端的 context editing，而不是自己改 messages 列表？
  - 我们用的模型有 "preserved thinking"：每个 thinking 块绑定了它产生时的完整历史。
    如果在客户端删改之前的消息，后面所有 thinking 块都会失效（可能直接返回 400）。
  - 服务端清理时，我们发出去的 messages 保持不变，API 只在送给模型之前改写它自己的副本，
    所以不算修改历史；本地的 messages 也完整保留，方便调试。

摘要为什么替换"整个"历史，而不是"摘要 + 保留最近几轮原样的消息"？
  - 同样是 preserved thinking：保留下来的那几轮里的 thinking 块，是在完整历史下产生的。
    把它们接在摘要后面重新发送，前面的历史变了，这些块就失效了。
  - 所以我们把最近一轮的工具结果渲染成纯文本放进新的那条消息里：原文还在，
    但不再是带 thinking 的 assistant 消息。新的 messages 只有一条 user 消息，不依赖任何旧的 thinking。
"""

import json
import time
from dataclasses import dataclass

import anthropic

from triage.models import request_cost, resolve
from triage.retry import call_with_deadline

STRATEGIES = ["none", "clear_tool_results", "summarize"]

CONTEXT_EDITING_BETA = "context-management-2025-06-27"


@dataclass(frozen=True)
class ClearToolResultsSettings:
    # 单次请求的输入超过这么多 token 时开始清理。官方默认是 10 万；
    # 我们的日志片段每段最多 200 行（约 5 千到 8 千 token），设低一些才能在 eval 里看到效果。
    trigger_input_tokens: int = 10_000
    # 保留最近几次工具调用的结果，更早的清掉
    keep_tool_uses: int = 3


def request_kwargs(strategy: str, clear: ClearToolResultsSettings = ClearToolResultsSettings()) -> dict:
    """返回这个策略需要加到 messages.create 请求里的参数（betas 由调用方合并）。"""
    if strategy in ("none", "summarize"):  # summarize 在客户端做，不需要额外的请求参数
        return {}
    if strategy == "clear_tool_results":
        return {
            "betas": [CONTEXT_EDITING_BETA],
            "context_management": {
                "edits": [
                    {
                        "type": "clear_tool_uses_20250919",
                        "trigger": {"type": "input_tokens", "value": clear.trigger_input_tokens},
                        "keep": {"type": "tool_uses", "value": clear.keep_tool_uses},
                        # submit_triage 是最终结论，不清理
                        "exclude_tools": ["submit_triage"],
                    }
                ]
            },
        }
    raise ValueError(f"Unknown context strategy {strategy!r}. Choose from {', '.join(STRATEGIES)}.")


def cleared_stats(response) -> tuple[int, int]:
    """从响应里读出这次请求清掉了几次工具调用、多少 token。没有清理时返回 (0, 0)。"""
    cm = getattr(response, "context_management", None)
    uses = tokens = 0
    for edit in getattr(cm, "applied_edits", None) or []:
        uses += getattr(edit, "cleared_tool_uses", 0) or 0
        tokens += getattr(edit, "cleared_input_tokens", 0) or 0
    return uses, tokens


def merge_kwargs(*parts: dict) -> dict:
    """合并多组请求参数，betas 列表拼在一起。"""
    merged: dict = {}
    betas: list[str] = []
    for part in parts:
        for key, value in part.items():
            if key == "betas":
                betas += [b for b in value if b not in betas]
            else:
                merged[key] = value
    if betas:
        merged["betas"] = betas
    return merged


# ---------------------------------------------------------------------------
# summarize：客户端摘要
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SummarizeSettings:
    # 上一次请求的输入超过这么多 token，就在下一次请求之前先做一次摘要
    trigger_input_tokens: int = 10_000
    summary_max_tokens: int = 2_000


SUMMARIZER_PROMPT = """You are helping a CI failure triage agent that ran out of room in its context.
Below is the transcript of its investigation so far: its tool calls on a CI log and what they returned.

Write a summary the agent can continue from. Include:
- which parts of the log it has already read (tools and line ranges), so it does not read them again
- the key evidence lines, quoted exactly, with their line numbers
- hypotheses it has confirmed or ruled out, and why
- what it should check next, if anything

Keep it under 300 words. Output only the summary."""


@dataclass
class Compaction:
    messages: list[dict]        # 替换后的新历史
    summary: str
    input_tokens: int           # 摘要这次调用本身的 token 和成本
    output_tokens: int
    cost_usd: float


def _get(block, key, default=None):
    """content 里有我们自己写的 dict，也有 SDK 返回的对象，两种都能读。"""
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def render_transcript(messages: list[dict]) -> str:
    """把 messages 渲染成纯文本：任务、模型的文字、工具调用和结果。thinking 块不渲染。"""
    lines: list[str] = []
    for msg in messages:
        content = msg["content"]
        if isinstance(content, str):
            lines.append(f"[{msg['role']}] {content}")
            continue
        for block in content:
            kind = _get(block, "type")
            if kind == "text" and _get(block, "text"):
                lines.append(f"[{msg['role']}] {_get(block, 'text')}")
            elif kind == "tool_use":
                lines.append(f"[tool call] {_get(block, 'name')}({json.dumps(_get(block, 'input'))})")
            elif kind == "tool_result":
                prefix = "[tool error]" if _get(block, "is_error") else "[tool result]"
                lines.append(f"{prefix}\n{_get(block, 'content')}")
    return "\n\n".join(lines)


def summarize_history(
    client: anthropic.Anthropic,
    messages: list[dict],
    task: str,
    model: str,
    deadline: float,
    settings: SummarizeSettings = SummarizeSettings(),
) -> Compaction:
    """把 messages 总结成一段摘要，返回只有一条 user 消息的新历史。

    只能在一轮工具结果追加完之后调用（messages 以 tool_result 的 user 消息结尾），
    这样不会把一个还在等结果的 tool_use 切开。
    """
    response = call_with_deadline(
        client,
        lambda c: c.messages.create(
            model=resolve(model).id,
            max_tokens=settings.summary_max_tokens,
            system=SUMMARIZER_PROMPT,
            messages=[{"role": "user", "content": f"<transcript>\n{render_transcript(messages)}\n</transcript>"}],
            output_config={"effort": "low"},
        ),
        deadline,
    )
    summary = "".join(b.text for b in response.content if b.type == "text").strip()

    # 最近一轮的工具结果保留原文（渲染成文本），模型接着往下查时不会丢掉刚看到的内容
    latest = render_transcript(messages[-2:]) if len(messages) >= 2 else ""
    new_message = (
        f"{task}\n\n"
        f"You already investigated part of this log. Summary of your work so far:\n"
        f"<summary>\n{summary}\n</summary>\n\n"
        f"Your most recent tool calls and their results, verbatim:\n"
        f"<latest>\n{latest}\n</latest>\n\n"
        f"Continue the investigation without repeating work, or call submit_triage if you have enough evidence."
    )
    usage = response.usage
    return Compaction(
        messages=[{"role": "user", "content": new_message}],
        summary=summary,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=request_cost(model, usage.input_tokens, usage.output_tokens),
    )
