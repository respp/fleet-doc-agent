"""Read-only access to the synthetic fleet documents.

Everything here is plain Python so it can be tested without MCP or a model.
The MCP server in `mcp_server.py` is a thin layer on top of `DocumentStore`.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from importlib import resources
from typing import Any

DOC_TYPES = ("inspection", "registration", "toll_statement")


class NotFoundError(LookupError):
    pass


class DocumentStore:
    def __init__(self, data: dict[str, Any]):
        self.trucks = {t["id"]: t for t in data["trucks"]}
        self.documents = {d["id"]: d for d in data["documents"]}

    @classmethod
    def load_default(cls) -> DocumentStore:
        raw = resources.files("fleetdoc").joinpath("data/documents.json").read_text()
        return cls(json.loads(raw))

    def _check_truck(self, truck_id: str) -> None:
        if truck_id not in self.trucks:
            raise NotFoundError(f"unknown truck {truck_id!r}")

    def search(
        self,
        query: str = "",
        truck_id: str | None = None,
        doc_type: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Return document summaries, newest first, filtered by truck, type and words."""
        if truck_id:
            self._check_truck(truck_id)
        if doc_type and doc_type not in DOC_TYPES:
            raise ValueError(f"doc_type must be one of {', '.join(DOC_TYPES)}")
        words = [w for w in query.lower().split() if w]
        hits = []
        for doc in self.documents.values():
            if truck_id and doc["truck_id"] != truck_id:
                continue
            if doc_type and doc["type"] != doc_type:
                continue
            text = f"{doc['id']} {doc['title']} {doc['type']}".lower()
            if words and not any(w in text for w in words):
                continue
            hits.append(doc)
        hits.sort(key=lambda d: d["date"], reverse=True)
        return [
            {k: d[k] for k in ("id", "type", "truck_id", "date", "title")}
            for d in hits[: max(1, min(limit, 20))]
        ]

    def get(self, doc_id: str) -> dict[str, Any]:
        try:
            return self.documents[doc_id]
        except KeyError:
            raise NotFoundError(f"unknown document {doc_id!r}") from None

    def open_violations(self, truck_id: str) -> dict[str, Any]:
        """Violations from inspections that were never closed."""
        self._check_truck(truck_id)
        open_items = []
        for doc in self.documents.values():
            if doc["truck_id"] != truck_id or doc["type"] != "inspection":
                continue
            for v in doc["violations"]:
                if v["closed_on"] is None:
                    open_items.append({"inspection_id": doc["id"], "date": doc["date"], **v})
        return {
            "truck_id": truck_id,
            "open_violations": open_items,
            "out_of_service": any(v["out_of_service"] for v in open_items),
        }

    def toll_spend(self, truck_id: str, start: str, end: str) -> dict[str, Any]:
        """Sum toll transactions between two dates, both included."""
        self._check_truck(truck_id)
        first, last = date.fromisoformat(start), date.fromisoformat(end)
        if first > last:
            raise ValueError("start must be on or before end")
        total = Decimal("0")
        count = 0
        for doc in self.documents.values():
            if doc["truck_id"] != truck_id or doc["type"] != "toll_statement":
                continue
            for tx in doc["transactions"]:
                if first <= date.fromisoformat(tx["date"]) <= last:
                    # Decimal from str: 36.75 * 3 has to be 110.25, not 110.24999.
                    total += Decimal(str(tx["amount_usd"]))
                    count += 1
        return {
            "truck_id": truck_id,
            "start": start,
            "end": end,
            "transactions": count,
            "total_usd": f"{total:.2f}",
        }
