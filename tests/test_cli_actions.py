"""CLI: run pauses on an overcharge; pending / approve / reject / holds; show-trace renders the harness events."""
from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from verdictiq.cli import app

runner = CliRunner()
RUN_ID = re.compile(r"AWAITING_APPROVAL · run (\S+)")


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("VERDICTIQ_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("VERDICTIQ_HOLDS_DIR", str(tmp_path / "holds"))
    return tmp_path


def _run_04() -> str:
    res = runner.invoke(app, ["run", "--case", "case_04", "--llm", "mock"])
    assert res.exit_code == 0, res.output
    assert "AWAITING_APPROVAL" in res.output and "Payment hold proposal" in res.output
    m = RUN_ID.search(res.output)
    assert m, res.output
    return m.group(1)


def test_run_case_04_prints_awaiting_and_run_id(dirs):
    run_id = _run_04()
    assert (dirs / "runs" / f"{run_id}.jsonl").is_file()
    assert (dirs / "runs" / "checkpoints.sqlite").is_file()


def test_pending_then_approve_then_holds():
    run_id = _run_04()
    res = runner.invoke(app, ["pending"])
    assert res.exit_code == 0 and run_id in res.output, res.output
    res = runner.invoke(app, ["approve", run_id])
    assert res.exit_code == 0, res.output
    assert "HELD" in res.output and "623.04" in res.output
    res = runner.invoke(app, ["holds"])
    assert res.exit_code == 0 and "623.04" in res.output and "local-user" in res.output, res.output
    res = runner.invoke(app, ["pending"])
    assert "No runs awaiting approval." in res.output


def test_approve_twice_exit_2():
    run_id = _run_04()
    assert runner.invoke(app, ["approve", run_id, "--by", "bob"]).exit_code == 0
    res = runner.invoke(app, ["approve", run_id])
    assert res.exit_code == 2 and "not awaiting approval" in res.output
    assert "Traceback" not in res.output


def test_approve_unknown_exit_2_no_traceback():
    res = runner.invoke(app, ["approve", "nope-123"])
    assert res.exit_code == 2, res.output
    assert "no run nope-123" in res.output and "Traceback" not in res.output


def test_reject_blank_reason_exit_2():
    run_id = _run_04()
    res = runner.invoke(app, ["reject", run_id])
    assert res.exit_code == 2  # Typer: missing required --reason
    res = runner.invoke(app, ["reject", run_id, "--reason", "  "])
    assert res.exit_code == 2 and "reject needs --reason" in res.output and "Traceback" not in res.output
    res = runner.invoke(app, ["reject", run_id, "--reason", "rate agreed"])
    assert res.exit_code == 0 and "REJECTED" in res.output, res.output


def test_corrupt_register_exit_2(dirs):
    run_id = _run_04()
    (dirs / "holds").mkdir(parents=True, exist_ok=True)
    (dirs / "holds" / "register.jsonl").write_text("{not json\n", encoding="utf-8")
    res = runner.invoke(app, ["approve", run_id])
    assert res.exit_code == 2 and "line 1" in res.output and "Traceback" not in res.output
    assert runner.invoke(app, ["holds"]).exit_code == 2


def test_no_action_flag_skips_proposal(dirs):
    res = runner.invoke(app, ["run", "--case", "case_04", "--llm", "mock", "--no-action"])
    assert res.exit_code == 0, res.output
    assert "AWAITING_APPROVAL" not in res.output and "Payment hold proposal" not in res.output
    assert "No runs awaiting approval." in runner.invoke(app, ["pending"]).output


def test_show_trace_renders_paused_and_approval_kinds():
    run_id = _run_04()
    runner.invoke(app, ["approve", run_id])
    res = runner.invoke(app, ["show-trace", f"{run_id}.jsonl"])
    assert res.exit_code == 0, res.output
    for kind in ("run_paused", "run_resumed", "approval", "action", "run_end"):
        assert kind in res.output


def test_show_trace_renders_new_kinds():
    pytest.importorskip("verdictiq.harness.faults")  # --fault arrives with Task 5
    res = runner.invoke(app, ["run", "--case", "case_12", "--llm", "mock", "--fault", "find_amendment=raise"])
    assert res.exit_code == 0, res.output
    m = re.search(r"Trace file: .*?([^/\\\s]+\.jsonl)", res.output)
    assert m, res.output
    res = runner.invoke(app, ["show-trace", m.group(1)])
    assert res.exit_code == 0 and "tool_error" in res.output
