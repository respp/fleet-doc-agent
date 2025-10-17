import json

from fleetdoc.agent import RunRecord
from fleetdoc.evals import CASES, grade, main


def record(answer, tools=(), **kw):
    calls = [{"name": t, "input": {}, "is_error": False} for t in tools]
    return RunRecord(question="q", answer=answer, tool_calls=calls, turns=2, **kw)


def test_grader_catches_missing_fact_and_missing_tool():
    case = {"id": "c", "must_call": ["toll_spend"], "answer_contains": ["101.00"]}
    g = grade(case, record("about $100"))
    assert not g.passed
    assert g.reasons == ["did not call toll_spend", "answer is missing '101.00'"]


def test_grader_catches_a_closed_violation_reported_as_open():
    case = {"id": "c", "must_call": ["open_violations"], "answer_excludes": ["393.9(a)"]}
    g = grade(case, record("Open: 393.9(a) inoperable lamp", ["open_violations"]))
    assert g.reasons == ["answer should not mention '393.9(a)'"]


def test_grader_fails_runs_that_errored_or_used_tools_off_topic():
    case = {"id": "c", "max_tool_calls": 0}
    g = grade(case, record("", ["search_documents"], error="max_turns"))
    assert g.reasons == ["run error: max_turns", "1 tool calls, max 0"]


def test_cases_file_is_well_formed():
    cases = json.loads(CASES.read_text())
    assert len({c["id"] for c in cases}) == len(cases)
    assert all(c["question"] for c in cases)


def test_gate_end_to_end_with_rules_model(tmp_path):
    # Runs every case through the real MCP server over stdio.
    report = tmp_path / "report.json"
    assert main(["--report", str(report), "--min-pass", "1.0"]) == 0
    assert json.loads(report.read_text())["summary"]["pass_rate"] == 1.0


def test_gate_fails_on_a_bad_case(tmp_path):
    cases = tmp_path / "cases.json"
    bad = {"id": "bad", "question": "Open violations for TRK-105?", "answer_contains": ["396.3"]}
    cases.write_text(json.dumps([bad]))
    assert main(["--cases", str(cases), "--report", str(tmp_path / "r.json")]) == 1
