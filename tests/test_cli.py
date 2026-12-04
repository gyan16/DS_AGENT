"""CLI tests (task 10): scripted LLM + fake sandbox injected through the factories."""

import json

import pytest
from typer.testing import CliRunner

from dsagent import cli
from tests.test_approval import PLAN_V2, MetricsSandbox
from tests.test_graph import (  # noqa: F401
    CRITIC_OK,
    FEATURES,
    FIXED_CODE,
    PLAN,
    SUMMARY,
    ScriptedLLM,
    csv_path,
)

runner = CliRunner()


@pytest.fixture
def fakes(monkeypatch, tmp_path):
    def install(replies):
        llm = ScriptedLLM(replies)
        sandbox = MetricsSandbox(tmp_path)
        monkeypatch.setattr(cli, "make_llm", lambda cfg: llm)
        monkeypatch.setattr(cli, "make_sandbox", lambda cfg: sandbox)
        return llm, sandbox
    return install


def test_profile_command(csv_path):  # noqa: F811
    res = runner.invoke(cli.app, ["profile", str(csv_path), "--target", "target"])
    assert res.exit_code == 0, res.output
    assert "569 rows" in res.output and "binary" in res.output

    res = runner.invoke(cli.app, ["profile", str(csv_path), "-t", "target", "--json"])
    assert json.loads(res.output)["target_info"]["task_type"] == "binary"


def test_run_with_feedback_then_approve(csv_path, tmp_path, fakes):  # noqa: F811
    fakes([PLAN, PLAN_V2, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    res = runner.invoke(
        cli.app, ["run", str(csv_path), "-t", "target", "--runs-dir", str(tmp_path / "runs")],
        input="Use PR-AUC please\ny\n",
    )
    assert res.exit_code == 0, res.output
    assert "Plan for review (revision 0)" in res.output
    assert "Plan for review (revision 1)" in res.output
    assert "done" in res.output and SUMMARY in res.output
    run_dirs = list((tmp_path / "runs").iterdir())
    rec = json.loads((run_dirs[0] / "run.json").read_text())
    assert [a["feedback"] for a in rec["approvals"]] == ["Use PR-AUC please", ""]
    assert rec["plan"]["metric"] == "pr_auc"


def test_run_rejected_exits_nonzero(csv_path, tmp_path, fakes):  # noqa: F811
    fakes([PLAN])
    res = runner.invoke(cli.app, ["run", str(csv_path), "-t", "target",
                                  "--runs-dir", str(tmp_path / "runs")], input="n\n")
    assert res.exit_code == 1 and "rejected" in res.output


def test_auto_approve_and_replay(csv_path, tmp_path, fakes):  # noqa: F811
    fakes([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    res = runner.invoke(cli.app, ["run", str(csv_path), "-t", "target", "--auto-approve",
                                  "--runs-dir", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    assert "Plan for review" not in res.output

    run_dir = next((tmp_path / "runs").iterdir())
    res = runner.invoke(cli.app, ["replay", str(run_dir)])
    assert res.exit_code == 0, res.output
    assert "✅ Metrics identical" in res.output


def test_run_with_mcp_tools(csv_path, tmp_path, monkeypatch):  # noqa: F811
    from dsagent.mcp_servers.client import McpTools
    from dsagent.mcp_servers.servers import data_server, sandbox_server

    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    monkeypatch.setattr(cli, "make_llm", lambda cfg: llm)
    monkeypatch.setattr(cli, "make_mcp_tools", lambda cfg, root: McpTools({
        "data": data_server(root), "sandbox": sandbox_server(root, MetricsSandbox(tmp_path))}))
    res = runner.invoke(cli.app, ["run", str(csv_path), "-t", "target", "--auto-approve",
                                  "--tools", "mcp", "--runs-dir", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    assert "Critic round 1: accept" in res.output
    rec = json.loads((next((tmp_path / "runs").iterdir()) / "run.json").read_text())
    assert rec["tools"] == "mcp" and rec["sandbox"]["via"] == "mcp"
