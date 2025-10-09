"""Model calls: prices and a single-model caller.

`client` is anything with an async `messages.create(...)`, which is the shape of
`anthropic.AsyncAnthropic`. Tests and the evals pass a fake with the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
