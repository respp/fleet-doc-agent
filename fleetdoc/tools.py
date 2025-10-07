"""Bridge between an MCP client session and the Anthropic tool-use format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mcp import ClientSession


@dataclass
class ToolOutput:
    text: str
    is_error: bool


class MCPToolbox:
    """Lists the tools of an MCP server once and calls them by name."""

    def __init__(self, session: ClientSession):
        self.session = session
        self.tools: list[dict[str, Any]] = []

    async def load(self) -> MCPToolbox:
        listed = await self.session.list_tools()
        self.tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.inputSchema}
            for t in listed.tools
        ]
        return self

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        result = await self.session.call_tool(name, arguments)
        text = "\n".join(c.text for c in result.content if c.type == "text")
        return ToolOutput(text=text, is_error=bool(result.isError))
