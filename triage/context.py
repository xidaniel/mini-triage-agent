"""上下文管理策略：agent 的对话历史越来越长时怎么处理。

agent 每一轮都要把完整的 messages 重新发给模型，包括之前每次工具调用返回的日志片段。
轮数一多，就会更贵、更慢，模型也更容易漏掉中间的信息。

可选策略（eval 里用 --context 对比）：
  - none                不处理，历史原样发送（基线）
  - clear_tool_results  清理旧的工具结果：输入超过阈值后，只保留最近几次工具调用的结果，
                        更早的结果换成占位

为什么用服务端的 context editing，而不是自己改 messages 列表？
  - 我们用的模型有 "preserved thinking"：每个 thinking 块绑定了它产生时的完整历史。
    如果在客户端删改之前的消息，后面所有 thinking 块都会失效（可能直接返回 400）。
  - 服务端清理时，我们发出去的 messages 保持不变，API 只在送给模型之前改写它自己的副本，
    所以不算修改历史；本地的 messages 也完整保留，方便调试。
"""

from dataclasses import dataclass

STRATEGIES = ["none", "clear_tool_results"]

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
    if strategy == "none":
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
