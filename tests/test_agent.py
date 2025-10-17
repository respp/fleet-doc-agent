import pytest
from conftest import ScriptedClient, make_message

from fleetdoc.agent import Agent
from fleetdoc.models import SingleModel
from fleetdoc.tools import ToolOutput

pytestmark = pytest.mark.anyio


class FakeToolbox:
    tools = [{"name": "toll_spend", "description": "", "input_schema": {"type": "object"}}]

    def __init__(self, outputs: dict[str, ToolOutput]):
        self.outputs = outputs
        self.calls = []

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self.outputs[name]


def tool_use(name, args, tool_id="toolu_1"):
    return {"type": "tool_use", "id": tool_id, "name": name, "input": args}


def text(t):
    return {"type": "text", "text": t}


async def test_tool_loop_sends_results_back_and_counts_cost():
    args = {"truck_id": "TRK-102", "start": "2025-08-01", "end": "2025-08-31"}
    client = ScriptedClient(
        [
            make_message([tool_use("toll_spend", args)], input=1000, output=50),
            make_message([text("TRK-102 paid $101.00 in August.")], input=1200, output=30),
        ]
    )
    toolbox = FakeToolbox({"toll_spend": ToolOutput('{"total_usd": "101.00"}', False)})
    record = await Agent(SingleModel(client, "claude-sonnet-4-5"), toolbox).run("tolls?")

    assert record.answer == "TRK-102 paid $101.00 in August."
    assert toolbox.calls == [("toll_spend", args)]
    assert record.turns == 2
    assert (record.input_tokens, record.output_tokens) == (2200, 80)
    # 2200 in at $3/MTok + 80 out at $15/MTok
    assert record.cost_usd == pytest.approx(0.0066 + 0.0012)

    # second call carries the assistant tool_use and the matching tool_result
    sent = client.calls[1]["messages"]
    assert sent[1]["content"][0]["type"] == "tool_use"
    assert sent[2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": '{"total_usd": "101.00"}',
        "is_error": False,
    }


async def test_tool_errors_are_passed_to_the_model_not_raised():
    client = ScriptedClient(
        [
            make_message([tool_use("toll_spend", {"truck_id": "TRK-999"})]),
            make_message([text("TRK-999 does not exist.")]),
        ]
    )
    toolbox = FakeToolbox({"toll_spend": ToolOutput("unknown truck 'TRK-999'", True)})
    record = await Agent(SingleModel(client, "claude-sonnet-4-5"), toolbox).run("q")
    assert record.error is None
    assert record.tool_calls[0]["is_error"] is True
    assert client.calls[1]["messages"][2]["content"][0]["is_error"] is True


async def test_stops_at_max_turns():
    looping = [make_message([tool_use("toll_spend", {}, f"toolu_{i}")]) for i in range(5)]
    client = ScriptedClient(looping)
    toolbox = FakeToolbox({"toll_spend": ToolOutput("{}", False)})
    record = await Agent(SingleModel(client, "claude-haiku-4-5"), toolbox, max_turns=3).run("q")
    assert record.error == "max_turns"
    assert record.turns == 3
    assert len(client.calls) == 3


async def test_truncated_answer_is_flagged():
    client = ScriptedClient([make_message([text("TRK-104 has two")], stop_reason="max_tokens")])
    record = await Agent(SingleModel(client, "claude-sonnet-4-5"), FakeToolbox({})).run("q")
    assert record.answer == "TRK-104 has two"
    assert record.error == "max_tokens"
