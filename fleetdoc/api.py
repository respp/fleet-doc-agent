"""HTTP service around the agent.

POST /ask runs the agent on one question. Every run is logged as one JSON line
(tokens, cost, latency, tool calls, failures) and added to the counters behind
GET /stats, which is what a dashboard or an alarm would read.

Run it with `uvicorn fleetdoc.api:app`. It starts the MCP server as a child
process on stdio, like any other MCP client would.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field

from fleetdoc.agent import Agent, ModelCaller, RunRecord
from fleetdoc.models import FallbackModels
from fleetdoc.tools import MCPToolbox

log = logging.getLogger("fleetdoc.runs")

McpConnect = Callable[[], AbstractAsyncContextManager[ClientSession]]


@asynccontextmanager
async def stdio_mcp() -> AsyncIterator[ClientSession]:
    params = StdioServerParameters(command=sys.executable, args=["-m", "fleetdoc.mcp_server"])
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


def anthropic_models() -> FallbackModels:
    import anthropic

    models = os.environ.get("FLEETDOC_MODELS", "claude-sonnet-4-5,claude-haiku-4-5").split(",")
    return FallbackModels(anthropic.AsyncAnthropic(max_retries=0), [m.strip() for m in models])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@dataclass
class Stats:
    runs: int = 0
    errors: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    total_latency_ms: int = 0

    def add(self, record: RunRecord) -> None:
        self.runs += 1
        self.errors += record.error is not None
        self.retries += len(record.failures)
        self.input_tokens += record.input_tokens
        self.output_tokens += record.output_tokens
        self.cost_usd += record.cost_usd
        self.total_latency_ms += record.latency_ms

    def to_dict(self) -> dict[str, float | int]:
        avg = self.total_latency_ms / self.runs if self.runs else 0
        return {
            "runs": self.runs,
            "errors": self.errors,
            "retries": self.retries,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "avg_latency_ms": round(avg),
        }


def create_app(
    model: Callable[[], ModelCaller] = anthropic_models,
    connect: McpConnect = stdio_mcp,
    max_turns: int = 6,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            session = await stack.enter_async_context(connect())
            toolbox = await MCPToolbox(session).load()
            app.state.agent = Agent(model(), toolbox, max_turns=max_turns)
            app.state.stats = Stats()
            yield

    app = FastAPI(title="fleet-doc-agent", lifespan=lifespan)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/stats")
    async def stats() -> dict[str, float | int]:
        return app.state.stats.to_dict()

    @app.post("/ask")
    async def ask(req: AskRequest) -> dict:
        agent: Agent = app.state.agent
        record = await agent.run(req.question)
        app.state.stats.add(record)
        if record.error == "all_models_failed":
            log.warning(json.dumps(record.to_dict()))
            raise HTTPException(503, "the model provider is unavailable, try again later")
        log.info(json.dumps(record.to_dict()))
        return record.to_dict()

    return app


def __getattr__(name: str) -> FastAPI:
    # `uvicorn fleetdoc.api:app` builds the real app lazily, so importing this
    # module in tests does not need an API key.
    if name == "app":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        return create_app()
    raise AttributeError(name)
