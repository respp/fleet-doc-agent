import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from fleetdoc.mcp_server import build_server
from fleetdoc.tools import MCPToolbox

pytestmark = pytest.mark.anyio


@pytest.fixture
async def toolbox():
    server = build_server()._mcp_server
    async with create_connected_server_and_client_session(server) as session:
        yield await MCPToolbox(session).load()


async def test_tools_are_listed_in_anthropic_format(toolbox):
    names = {t["name"] for t in toolbox.tools}
    assert names == {"search_documents", "get_document", "open_violations", "toll_spend"}
    toll = next(t for t in toolbox.tools if t["name"] == "toll_spend")
    assert toll["input_schema"]["required"] == ["truck_id", "start", "end"]
    assert toll["description"]


async def test_call_returns_json_text(toolbox):
    out = await toolbox.call(
        "toll_spend", {"truck_id": "TRK-104", "start": "2025-08-01", "end": "2025-08-31"}
    )
    assert not out.is_error
    assert json.loads(out.text)["total_usd"] == "45.00"


async def test_tool_errors_come_back_as_is_error(toolbox):
    out = await toolbox.call("get_document", {"doc_id": "NOPE-1"})
    assert out.is_error
    assert "NOPE-1" in out.text
