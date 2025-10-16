"""Run the agent on the golden cases in evals/cases.json and grade each run.

    python -m fleetdoc.evals                       # rules stand-in, no key (CI)
    python -m fleetdoc.evals --model claude-sonnet-4-5,claude-haiku-4-5

Exit code 1 when the pass rate is under --min-pass or the total cost is over
--max-cost-usd, so the same command can gate a merge or a deploy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fleetdoc.agent import Agent, ModelCaller, RunRecord
from fleetdoc.api import stdio_mcp
from fleetdoc.models import FallbackModels, SingleModel
from fleetdoc.rules_model import RulesModel
from fleetdoc.tools import MCPToolbox

CASES = Path(__file__).resolve().parent.parent / "evals" / "cases.json"


@dataclass
class Grade:
    case_id: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)


def grade(case: dict[str, Any], record: RunRecord) -> Grade:
    reasons = []
    answer = record.answer.lower()
    called = [c["name"] for c in record.tool_calls]
    if record.error:
        reasons.append(f"run error: {record.error}")
    for tool in case.get("must_call", []):
        if tool not in called:
            reasons.append(f"did not call {tool}")
    if "max_tool_calls" in case and len(called) > case["max_tool_calls"]:
        reasons.append(f"{len(called)} tool calls, max {case['max_tool_calls']}")
    for text in case.get("answer_contains", []):
        if text.lower() not in answer:
            reasons.append(f"answer is missing {text!r}")
    for text in case.get("answer_excludes", []):
        if text.lower() in answer:
            reasons.append(f"answer should not mention {text!r}")
    if record.turns > case.get("max_turns", 4):
        reasons.append(f"{record.turns} turns, max {case.get('max_turns', 4)}")
    return Grade(case["id"], not reasons, reasons, record.to_dict())


async def run_evals(model: ModelCaller, cases: list[dict[str, Any]]) -> list[Grade]:
    async with stdio_mcp() as session:
        agent = Agent(model, await MCPToolbox(session).load())
        return [grade(case, await agent.run(case["question"])) for case in cases]


def summarize(grades: list[Grade]) -> dict[str, Any]:
    records = [g.record for g in grades]
    latencies = sorted(r["latency_ms"] for r in records)
    return {
        "cases": len(grades),
        "passed": sum(g.passed for g in grades),
        "pass_rate": sum(g.passed for g in grades) / len(grades) if grades else 0.0,
        "cost_usd": round(sum(r["cost_usd"] for r in records), 6),
        "input_tokens": sum(r["input_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "p50_latency_ms": latencies[len(latencies) // 2] if latencies else 0,
        "retries": sum(len(r["failures"]) for r in records),
    }


def build_model(spec: str) -> ModelCaller:
    if spec == "rules":
        return SingleModel(RulesModel(), "rules")
    import anthropic

    names = [m.strip() for m in spec.split(",")]
    return FallbackModels(anthropic.AsyncAnthropic(max_retries=0), names)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="rules", help="'rules' or comma-separated Claude models")
    p.add_argument("--cases", type=Path, default=CASES)
    p.add_argument("--min-pass", type=float, default=0.9)
    p.add_argument("--max-cost-usd", type=float, default=0.50)
    p.add_argument("--report", type=Path, default=Path("evals/report.json"))
    args = p.parse_args(argv)

    cases = json.loads(args.cases.read_text())
    grades = asyncio.run(run_evals(build_model(args.model), cases))
    summary = summarize(grades)

    for g in grades:
        print(f"{'PASS' if g.passed else 'FAIL'}  {g.case_id:<24} {'; '.join(g.reasons)}")
    print(json.dumps(summary, indent=2))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "summary": summary, "grades": [g.__dict__ for g in grades]}
    args.report.write_text(json.dumps(report, indent=2))

    ok = summary["pass_rate"] >= args.min_pass and summary["cost_usd"] <= args.max_cost_usd
    if not ok:
        print(f"gate failed: need pass_rate >= {args.min_pass} and cost <= {args.max_cost_usd}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
