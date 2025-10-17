import anthropic
import httpx
import pytest
from conftest import ScriptedClient, make_message

from fleetdoc.agent import Agent
from fleetdoc.models import FallbackModels, cost_usd
from fleetdoc.tools import ToolOutput

pytestmark = pytest.mark.anyio

REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def overloaded():
    return anthropic.InternalServerError(
        "overloaded", response=httpx.Response(529, request=REQ), body=None
    )


def bad_request():
    return anthropic.BadRequestError(
        "bad request", response=httpx.Response(400, request=REQ), body=None
    )


class Sleeps:
    def __init__(self):
        self.delays = []

    async def __call__(self, delay):
        self.delays.append(delay)


def ok(model):
    return make_message([{"type": "text", "text": "ok"}], model=model)


async def test_retries_with_backoff_then_succeeds():
    client = ScriptedClient([overloaded(), overloaded(), ok("claude-sonnet-4-5")])
    sleep = Sleeps()
    models = FallbackModels(client, ["claude-sonnet-4-5"], retries=2, base_delay=0.5, sleep=sleep)
    result = await models.create(messages=[])
    assert result.message.model == "claude-sonnet-4-5"
    assert sleep.delays == [0.5, 1.0]
    assert result.failures == ["claude-sonnet-4-5: InternalServerError"] * 2


async def test_falls_back_to_next_model():
    client = ScriptedClient([overloaded(), overloaded(), ok("claude-haiku-4-5")])
    models = FallbackModels(
        client, ["claude-sonnet-4-5", "claude-haiku-4-5"], retries=1, sleep=Sleeps()
    )
    result = await models.create(messages=[])
    assert [c["model"] for c in client.calls] == [
        "claude-sonnet-4-5",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
    ]
    assert result.message.model == "claude-haiku-4-5"


async def test_client_errors_are_not_retried():
    client = ScriptedClient([bad_request(), ok("claude-haiku-4-5")])
    models = FallbackModels(client, ["claude-sonnet-4-5", "claude-haiku-4-5"], sleep=Sleeps())
    with pytest.raises(anthropic.BadRequestError):
        await models.create(messages=[])
    assert len(client.calls) == 1


async def test_agent_keeps_spent_tokens_when_every_model_fails():
    tool_turn = make_message(
        [{"type": "tool_use", "id": "toolu_1", "name": "toll_spend", "input": {}}],
        input=500,
        output=40,
    )
    client = ScriptedClient([tool_turn, overloaded(), overloaded()])
    models = FallbackModels(client, ["claude-sonnet-4-5"], retries=1, sleep=Sleeps())

    class Toolbox:
        tools = []

        async def call(self, name, arguments):
            return ToolOutput("{}", False)

    record = await Agent(models, Toolbox()).run("q")
    assert record.error == "all_models_failed"
    assert len(record.failures) == 2
    assert record.cost_usd == pytest.approx(cost_usd("claude-sonnet-4-5", 500, 40))


def test_unknown_model_has_no_price():
    with pytest.raises(ValueError):
        FallbackModels(ScriptedClient([]), ["gpt-5"])
