"""Model calls: prices, a single-model caller and retries with fallback.

`client` is anything with an async `messages.create(...)`, which is the shape of
`anthropic.AsyncAnthropic`. Tests and the evals pass a fake with the same shape.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import anthropic
from anthropic.types import Message

# USD per million tokens (input, output), from the Anthropic pricing page.
PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-4-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-opus-4-1": (15.00, 75.00),
    "rules": (0.0, 0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


@dataclass
class CallResult:
    message: Message
    failures: list[str] = field(default_factory=list)


class SingleModel:
    def __init__(self, client: Any, model: str):
        if model not in PRICES:
            raise ValueError(f"no price for {model!r}; add it to PRICES")
        self.client = client
        self.model = model

    async def create(self, **kwargs: Any) -> CallResult:
        return CallResult(await self.client.messages.create(model=self.model, **kwargs))


# Worth retrying: rate limits, 5xx (529 "overloaded" included), timeouts, dropped connections.
# A 400 or 401 will fail the same way on the next try, so those are raised right away.
RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
)


class AllModelsFailed(RuntimeError):
    def __init__(self, failures: list[str]):
        super().__init__("all models failed: " + "; ".join(failures))
        self.failures = failures


class FallbackModels:
    """Try each model in order; retry each one a few times with backoff.

    The client should be built with `max_retries=0` so the SDK does not retry
    under us and the failures show up in the run record.
    """

    def __init__(
        self,
        client: Any,
        models: list[str],
        retries: int = 2,
        base_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        unknown = [m for m in models if m not in PRICES]
        if not models or unknown:
            raise ValueError(f"need at least one priced model, unknown: {unknown}")
        self.client = client
        self.models = models
        self.retries = retries
        self.base_delay = base_delay
        self.sleep = sleep

    async def create(self, **kwargs: Any) -> CallResult:
        failures: list[str] = []
        for model in self.models:
            for attempt in range(self.retries + 1):
                try:
                    msg = await self.client.messages.create(model=model, **kwargs)
                    return CallResult(msg, failures)
                except RETRYABLE as exc:
                    failures.append(f"{model}: {type(exc).__name__}")
                    if attempt < self.retries:
                        await self.sleep(self.base_delay * 2**attempt)
        raise AllModelsFailed(failures)
