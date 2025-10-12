"""The agent loop: ask the model, run the tools it asks for, repeat.

No framework on purpose. The loop is short, and owning it makes the limits
(turns, tokens, cost) and the per-run record easy to see and to test.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from fleetdoc.models import AllModelsFailed, CallResult, cost_usd
from fleetdoc.tools import ToolOutput

SYSTEM_PROMPT = """You answer questions from a fleet compliance team about their trucks.
Use the tools for every fact: inspections, violations, registrations and toll statements.
Quote document ids and amounts exactly as the tools return them.
If a tool says a truck or document does not exist, say so plainly. Never guess."""


class ModelCaller(Protocol):
    async def create(self, **kwargs: Any) -> CallResult: ...


class Toolbox(Protocol):
    tools: list[dict[str, Any]]

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolOutput: ...


@dataclass
class RunRecord:
    question: str
    answer: str = ""
    models: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    failures: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    def __init__(
        self,
        model: ModelCaller,
        toolbox: Toolbox,
        max_turns: int = 6,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.toolbox = toolbox
        self.max_turns = max_turns
        self.max_tokens = max_tokens

    async def run(self, question: str) -> RunRecord:
        record = RunRecord(question=question)
        started = time.perf_counter()
        try:
            await self._loop(question, record)
        except AllModelsFailed as exc:
            # Keep what earlier turns already spent: those tokens were billed.
            record.failures.extend(exc.failures)
            record.error = "all_models_failed"
        finally:
            record.latency_ms = int((time.perf_counter() - started) * 1000)
        return record

    async def _loop(self, question: str, record: RunRecord) -> None:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        while record.turns < self.max_turns:
            record.turns += 1
            result = await self.model.create(
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=self.toolbox.tools,
                max_tokens=self.max_tokens,
            )
            msg = result.message
            record.failures.extend(result.failures)
            record.models.append(msg.model)
            record.input_tokens += msg.usage.input_tokens
            record.output_tokens += msg.usage.output_tokens
            record.cost_usd += cost_usd(msg.model, msg.usage.input_tokens, msg.usage.output_tokens)
            content = [b.model_dump(exclude_none=True) for b in msg.content]
            messages.append({"role": "assistant", "content": content})

            if msg.stop_reason != "tool_use":
                record.answer = "".join(b.text for b in msg.content if b.type == "text").strip()
                if msg.stop_reason == "max_tokens":
                    record.error = "max_tokens"
                return

            results = []
            for block in msg.content:
                if block.type != "tool_use":
                    continue
                out = await self.toolbox.call(block.name, block.input)
                record.tool_calls.append(
                    {"name": block.name, "input": block.input, "is_error": out.is_error}
                )
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": out.text,
                        "is_error": out.is_error,
                    }
                )
            messages.append({"role": "user", "content": results})

        record.error = "max_turns"
