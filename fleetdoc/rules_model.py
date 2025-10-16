"""A deterministic stand-in for the model, used by tests and by the evals in CI.

It has the same shape as `anthropic.AsyncAnthropic` (`messages.create`) and
returns real `anthropic.types.Message` objects, so the agent loop, the MCP
tools, the cost accounting and the graders all run for real. Only the
"thinking" is replaced: it picks a tool from keywords and then repeats what
the tool returned. It is not smart, and it is not meant to be: it keeps CI
free of API keys. The same evals run against Claude with `--model`.
"""

from __future__ import annotations

import calendar
import json
import re
from itertools import count
from typing import Any

from anthropic.types import Message

TRUCK = re.compile(r"\bTRK-\d{3}\b")
DOC = re.compile(r"\b(?:INS|REG|TOL)-[\w-]+\b")
MONTH = re.compile(r"\b(20\d\d)-(0[1-9]|1[0-2])\b")
_ids = count(1)


def _tokens(payload: Any) -> int:
    # Rough estimate, about 4 characters per token; good enough for a stand-in.
    return max(1, len(json.dumps(payload, default=str)) // 4)


def pick_tool(question: str) -> tuple[str, dict[str, Any]] | None:
    q = question.lower()
    truck = TRUCK.search(question)
    if doc := DOC.search(question):
        return "get_document", {"doc_id": doc.group()}
    if truck and "toll" in q and (month := MONTH.search(question)):
        year, mon = int(month.group(1)), int(month.group(2))
        last = calendar.monthrange(year, mon)[1]
        start, end = f"{year}-{mon:02d}-01", f"{year}-{mon:02d}-{last:02d}"
        return "toll_spend", {"truck_id": truck.group(), "start": start, "end": end}
    if truck and ("violation" in q or "out of service" in q):
        return "open_violations", {"truck_id": truck.group()}
    if truck and "registration" in q:
        return "search_documents", {"truck_id": truck.group(), "doc_type": "registration"}
    if truck and "inspection" in q:
        args = {"truck_id": truck.group(), "doc_type": "inspection", "limit": 1}
        return "search_documents", args
    return None


class RulesModel:
    def __init__(self) -> None:
        self.messages = self

    async def create(self, *, model: str, messages: list[dict[str, Any]], **_: Any) -> Message:
        last = messages[-1]["content"]
        if isinstance(last, str):
            tool = pick_tool(last)
            if tool is None:
                content = [
                    {"type": "text", "text": "I can't answer that from the fleet documents."}
                ]
                stop = "end_turn"
            else:
                name, args = tool
                tool_id = f"toolu_rules_{next(_ids)}"
                content = [{"type": "tool_use", "id": tool_id, "name": name, "input": args}]
                stop = "tool_use"
        else:
            result = next(b for b in last if b["type"] == "tool_result")
            prefix = "The tool returned an error: " if result.get("is_error") else ""
            content = [{"type": "text", "text": prefix + result["content"]}]
            stop = "end_turn"
        return Message.model_validate(
            {
                "id": f"msg_rules_{next(_ids)}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": content,
                "stop_reason": stop,
                "stop_sequence": None,
                "usage": {"input_tokens": _tokens(messages), "output_tokens": _tokens(content)},
            }
        )
