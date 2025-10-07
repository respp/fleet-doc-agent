"""MCP server that exposes the fleet documents as tools.

Run it on stdio with `python -m fleetdoc.mcp_server`. Any MCP client can use it
(Claude Desktop, Claude Code, or the agent in this repo).
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from fleetdoc.store import DocumentStore


def build_server(store: DocumentStore | None = None) -> FastMCP:
    store = store or DocumentStore.load_default()
    mcp = FastMCP("fleet-docs")

    @mcp.tool()
    def search_documents(
        query: str = "",
        truck_id: str | None = None,
        doc_type: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find fleet documents, newest first.

        doc_type is one of: inspection, registration, toll_statement.
        Returns summaries; call get_document for the full record.
        """
        return store.search(query, truck_id, doc_type, limit)

    @mcp.tool()
    def get_document(doc_id: str) -> dict[str, Any]:
        """Return one document by id, with violations or toll transactions."""
        return store.get(doc_id)

    @mcp.tool()
    def open_violations(truck_id: str) -> dict[str, Any]:
        """List inspection violations that are still open for a truck,
        and whether any of them puts the truck out of service."""
        return store.open_violations(truck_id)

    @mcp.tool()
    def toll_spend(truck_id: str, start: str, end: str) -> dict[str, Any]:
        """Total toll spend for a truck between two ISO dates (YYYY-MM-DD), both included."""
        return store.toll_spend(truck_id, start, end)

    return mcp


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
