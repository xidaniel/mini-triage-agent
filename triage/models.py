"""可选的模型、价格和每个模型需要的请求参数。eval 用它对比不同模型的成本。"""

from dataclasses import dataclass

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class ModelInfo:
    id: str
    input_per_mtok: float          # 美元 / 百万输入 token
    output_per_mtok: float         # 美元 / 百万输出 token
    supports_fallback: bool        # 是否支持服务端 refusal fallback
    long_prompt_threshold: int | None = None   # 超过这个输入 token 数的请求按长 prompt 价格计
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None


# 价格来自 Anthropic 官方价格表（2026 年 12 月）
MODELS: dict[str, ModelInfo] = {
    "opus": ModelInfo("claude-opus-5-5", 4.00, 20.00, supports_fallback=True),
    "sonnet": ModelInfo("claude-sonnet-5-5", 2.00, 10.00, supports_fallback=True),
    "haiku": ModelInfo(
        "claude-haiku-5-5", 0.10, 0.50, supports_fallback=False,
        long_prompt_threshold=100_000, long_input_per_mtok=0.50, long_output_per_mtok=2.50,
    ),
}
EFFORTS = ["low", "medium", "high"]


def resolve(model: str) -> ModelInfo:
    """接受别名 (opus/sonnet/haiku) 或完整模型 ID。"""
    if model in MODELS:
        return MODELS[model]
    for info in MODELS.values():
        if info.id == model:
            return info
    raise ValueError(f"Unknown model {model!r}. Choose from {', '.join(MODELS)}.")


def request_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """一次请求的美元成本。Haiku 的长 prompt 按更高的价格计算。"""
    m = resolve(model)
    in_price, out_price = m.input_per_mtok, m.output_per_mtok
    if m.long_prompt_threshold and input_tokens > m.long_prompt_threshold:
        in_price, out_price = m.long_input_per_mtok, m.long_output_per_mtok
    return input_tokens / 1e6 * in_price + output_tokens / 1e6 * out_price


def fallback_kwargs(model: str) -> dict:
    """支持的模型开启服务端 refusal fallback：被安全策略拒绝时自动换模型重试。"""
    if resolve(model).supports_fallback:
        return {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    return {}
