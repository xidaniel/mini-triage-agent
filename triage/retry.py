"""带截止时间的 API 调用和重试。

SDK 自己也会重试，但它的超时是"每次尝试"的：超时 60 秒、重试 2 次，最坏要等 180 秒。
这里改成整体截止时间 (deadline)：每次尝试只给剩余的时间，并且自己控制重试，
这样"最多等 N 秒"是真的最多 N 秒。
"""

import time
from collections.abc import Callable
from typing import TypeVar

import anthropic

T = TypeVar("T")

# 值得重试的错误：限流、服务端 5xx / 过载、网络问题。参数错误 (4xx) 重试也没用，直接抛出。
RETRYABLE = (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError)


class DeadlineExceeded(RuntimeError):
    pass


def call_with_deadline(
    client: anthropic.Anthropic,
    call: Callable[[anthropic.Anthropic], T],
    deadline: float,
    max_attempts: int = 3,
    base_delay: float = 1.0,
) -> T:
    """执行 call(client)，失败时指数退避重试，所有尝试加起来不超过 deadline (time.monotonic())。"""
    for attempt in range(1, max_attempts + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise DeadlineExceeded("超过了截止时间")
        try:
            # 这次尝试只给剩余时间，并关掉 SDK 自己的重试，由这里统一控制
            return call(client.with_options(timeout=remaining, max_retries=0))
        except anthropic.APITimeoutError as e:
            raise DeadlineExceeded("请求超时，超过了截止时间") from e
        except RETRYABLE:
            delay = base_delay * 2 ** (attempt - 1)
            if attempt == max_attempts or time.monotonic() + delay >= deadline:
                raise
            time.sleep(delay)
    raise AssertionError("unreachable")
