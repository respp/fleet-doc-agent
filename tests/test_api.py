from contextlib import asynccontextmanager

import anthropic
import httpx
import pytest
from conftest import ScriptedClient
from fastapi.testclient import TestClient
from mcp.shared.memory import create_connected_server_and_client_session

from fleetdoc.api import create_app
from fleetdoc.mcp_server import build_server
from fleetdoc.models import FallbackModels, SingleModel
from fleetdoc.rules_model import RulesModel


@asynccontextmanager
async def memory_mcp():
    async with create_connected_server_and_client_session(build_server()._mcp_server) as s:
        yield s


@pytest.fixture
def client():
    app = create_app(model=lambda: SingleModel(RulesModel(), "rules"), connect=memory_mcp)
    with TestClient(app) as c:
        yield c


def test_ask_runs_the_agent_through_mcp(client):
    r = client.post("/ask", json={"question": "Open violations for TRK-104?"})
    assert r.status_code == 200
    body = r.json()
    assert "396.3(a)(1)" in body["answer"]
    assert [c["name"] for c in body["tool_calls"]] == ["open_violations"]
    assert body["turns"] == 2
    assert body["input_tokens"] > 0


def test_stats_add_up_runs(client):
    client.post("/ask", json={"question": "Open violations for TRK-104?"})
    client.post("/ask", json={"question": "Open violations for TRK-999?"})
    stats = client.get("/stats").json()
    assert stats["runs"] == 2
    assert stats["errors"] == 0
    assert stats["input_tokens"] > 0


def test_question_is_validated(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_provider_down_is_503_and_counted():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    down = [
        anthropic.APIConnectionError(request=req),
        anthropic.APIConnectionError(request=req),
    ]

    async def no_sleep(_):
        pass

    def model():
        return FallbackModels(
            ScriptedClient(down), ["claude-sonnet-4-5"], retries=1, sleep=no_sleep
        )

    with TestClient(create_app(model=model, connect=memory_mcp)) as c:
        r = c.post("/ask", json={"question": "Open violations for TRK-104?"})
        assert r.status_code == 503
        stats = c.get("/stats").json()
        assert (stats["runs"], stats["errors"], stats["retries"]) == (1, 1, 2)
