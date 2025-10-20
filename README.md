# fleet-doc-agent

A small AI agent that answers questions about truck compliance documents
(roadside inspections, violations, registrations and toll statements). It is
written in Python with the Anthropic SDK, gets its data through an MCP server,
runs behind a FastAPI endpoint, and has an eval suite that gates CI.

The data is synthetic: four trucks and nine documents in
`fleetdoc/data/documents.json`. Tests and evals run with no API key.

## How it fits together

```
 POST /ask {"question": "..."}           GET /stats
        |                                     ^
        v                                     |
 FastAPI (fleetdoc/api.py) ---- one JSON log line per run, counters
        |
 Agent loop (fleetdoc/agent.py)
   model -> tool_use -> MCP call -> tool_result -> model ... (max 6 turns)
   RunRecord: answer, tool calls, tokens, cost, latency, retries, error
        |                               |
        v                               v
 FallbackModels (models.py)      MCPToolbox (tools.py)
   claude-sonnet-4-5                   | stdio
   -> claude-haiku-4-5                 v
   retries with backoff          MCP server (mcp_server.py, FastMCP)
                                   search_documents, get_document,
                                   open_violations, toll_spend
                                         |
                                   DocumentStore (store.py)
```

## Run it

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && pip install --no-deps -e .

pytest -q                       # 29 tests, no key needed
python -m fleetdoc.evals        # evals with the rules stand-in model

export ANTHROPIC_API_KEY=...
python -m fleetdoc.evals --model claude-sonnet-4-5,claude-haiku-4-5
uvicorn fleetdoc.api:app
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Does TRK-104 have open violations?"}'
```

The MCP server also works on its own with any MCP client:
`python -m fleetdoc.mcp_server` (stdio).

## Evals

`evals/cases.json` has 11 golden cases. Each one says which tool the agent must
call and which facts the answer must (or must not) contain. Some of them are
there because they are easy to get wrong:

- `violations-closed-101`: the truck had a violation that was closed later. It
  must not be reported as open.
- `toll-duplicate-104`: two identical charges on the same day. Both count.
- `unknown-truck`: a truck that does not exist must give "not found", not an
  empty list that reads as "no violations".
- `off-topic`: no tool calls at all.

`python -m fleetdoc.evals` prints PASS/FAIL per case, the pass rate, tokens,
cost and p50 latency, writes `evals/report.json`, and exits 1 when the pass
rate is under `--min-pass` or the cost is over `--max-cost-usd`.

In CI the model is `RulesModel` (`fleetdoc/rules_model.py`): a deterministic
stand-in that picks a tool by keywords and repeats its result. It returns real
`anthropic.types.Message` objects, so the loop, the MCP server over stdio, the
cost math and the graders all run for real. It does not test the model's
judgment; for that the same command runs with `--model`.

## Design decisions

**No agent framework.** The loop in `agent.py` (`Agent._loop`) is under 50 lines. Owning it
makes the limits (turns, tokens) and the per-run record easy to read and to
test, and there is nothing a framework would add for one agent with four tools.

**Tools behind MCP, not as Python functions.** The agent only sees what
`list_tools` returns. The same server can be plugged into Claude Desktop or
another agent, and the agent can talk to a different server without changes.

**Tool errors go back to the model.** An unknown truck or document becomes a
`tool_result` with `is_error: true`, so the model can say "not found" instead
of the run crashing. A missing truck is an error, never an empty list.

**Retries are ours, not the SDK's.** The client is built with `max_retries=0`.
`FallbackModels` retries 429, 5xx (529 included), timeouts and connection
errors with exponential backoff, then moves to the next model. 4xx errors are
raised at once. Every retry is written to the run record and to `/stats`.

**Cost is counted per run, also on failure.** Tokens from each turn are priced
with the table in `models.py`. When every model fails mid-run, the tokens the
earlier turns already used stay in the record.

**Money in `Decimal`.** Toll amounts are summed as `Decimal` and returned as a
string with two decimals (`"101.00"`), so the answer can quote the exact amount
and no float rounding gets near it.

## Not done yet

No deploy: there is no Terraform, container image or tracing backend yet, and
the evals have only been run with the rules stand-in, not against Claude.

## License

MIT
