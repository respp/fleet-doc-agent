from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from anthropic.types import Message


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def make_message(content: list[dict[str, Any]], model: str = "claude-sonnet-4-5", **usage: int):
    stop = "tool_use" if any(b["type"] == "tool_use" for b in content) else "end_turn"
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": usage.pop("stop_reason", stop),
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("input", 100),
                "output_tokens": usage.get("output", 20),
            },
        }
    )


class ScriptedClient:
    """Fake AsyncAnthropic: returns (or raises) the next item of a script."""

    def __init__(self, script: list[Message | Exception | Callable[[str], Any]]):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
