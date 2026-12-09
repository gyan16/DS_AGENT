"""MCP servers and the MCP-backed tools the agent uses (weeks 3-4)."""

import json

import pandas as pd
import pytest

from dsagent.graph import build_graph
from dsagent.mcp_servers.client import McpToolError, McpTools, stdio_servers
from dsagent.mcp_servers.servers import data_server, sandbox_server
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
from tests.test_graph import (  # noqa: F401
    CRITIC_OK,
    FEATURES,
    FIXED_CODE,
    PLAN,
    SUMMARY,
    ScriptedLLM,
    _docker_ok,
    csv_path,
    inputs,
)


@pytest.fixture
def tools(csv_path, tmp_path):  # noqa: F811
    root = csv_path.parent
    servers = {"data": data_server(root), "sandbox": sandbox_server(root, MetricsSandbox(tmp_path))}
    with McpTools(servers) as t:
        yield t


def test_servers_list_their_tools(tools):
    assert set(tools.list_tools("data")) == {"profile_dataset", "check_metrics", "check_report",
                                             "compare_models"}
    assert set(tools.list_tools("sandbox")) == {"run_python", "describe_sandbox"}


def test_profile_over_mcp_matches_local(tools, csv_path):  # noqa: F811
    local = json.loads(json.dumps(profile_dataset(pd.read_csv(csv_path), "target")))
    assert tools.profile(str(csv_path), "target") == local


def test_checks_over_mcp(tools, csv_path):  # noqa: F811
    profile = tools.profile(str(csv_path), "target")
    bad = {**VALID_METRICS, "features_used": ["target"]}
    found = tools.call("data", "check_metrics", {"metrics": bad, "profile": profile})
    assert "TARGET_AS_FEATURE" in {f["code"] for f in found["findings"]}
    claims = tools.call("data", "check_report", {
        "report": "Statistically significant gain to 0.991.", "metrics": VALID_METRICS,
        "profile": profile})
    assert {f["code"] for f in claims["findings"]} == {"UNSUPPORTED_NUMBER"}  # linear vs dummy
    sig = tools.call("data", "compare_models", {"metrics": VALID_METRICS})
    assert sig["comparisons"]["linear_vs_dummy"]["significant"]
    no_folds = {**VALID_METRICS, "models": {k: {"mean": v["mean"]}
                                            for k, v in VALID_METRICS["models"].items()}}
    with pytest.raises(McpToolError, match="fold_scores"):
        tools.call("data", "compare_models", {"metrics": no_folds})


def test_files_outside_the_root_are_refused(tools, tmp_path):
    outside = tmp_path / "elsewhere.csv"
    outside.write_text("a,b\n1,2\n")
    with pytest.raises(McpToolError, match="outside the server's data root"):
        tools.profile(str(outside), "b")
    with pytest.raises(McpToolError, match="outside"):
        tools.run("print(1)", data_dir=tmp_path)
    assert tools.calls[-1] == {"server": "sandbox", "tool": "run_python", "ok": False}


def test_agent_runs_end_to_end_through_mcp(tools, csv_path):  # noqa: F811
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    final = build_graph(llm, tools, profiler=tools.profile).invoke(inputs(csv_path))
    assert final["status"] == "done" and final["metrics"]["best_model"] == "linear"
    assert [(c["server"], c["tool"]) for c in tools.calls] == [
        ("data", "profile_dataset"), ("sandbox", "run_python")]


# ------------------------------------------------------------------ real subprocesses (stdio)

def test_data_server_over_stdio(csv_path):  # noqa: F811
    servers = {"data": stdio_servers(csv_path.parent)["data"]}
    with McpTools(servers) as t:
        prof = t.profile(str(csv_path), "target")
    assert prof["n_rows"] == 569 and prof["target_info"]["task_type"] == "binary"


@pytest.mark.skipif(not _docker_ok(), reason="Docker daemon not available")
def test_sandbox_server_over_stdio_runs_in_docker(csv_path):  # noqa: F811
    from dsagent.sandbox.runner import SandboxRunner

    SandboxRunner().ensure_image()
    servers = {"sandbox": stdio_servers(csv_path.parent, timeout_s=60, memory="1g", cpus=1)[
        "sandbox"]}
    code = ("import json, pandas as pd, urllib.request\n"
            "df = pd.read_csv('/data/cancer.csv')\n"
            "try:\n    urllib.request.urlopen('https://example.com', timeout=3); net = True\n"
            "except Exception:\n    net = False\n"
            "json.dump({'rows': len(df), 'network': net}, open('/output/metrics.json', 'w'))\n")
    with McpTools(servers) as t:
        res = t.run(code, data_dir=csv_path.parent)
        info = t.describe()
    assert res.ok, res.stderr
    assert json.loads((res.output_dir / "metrics.json").read_text()) == {"rows": 569,
                                                                        "network": False}
    assert info["via"] == "mcp" and info["limits"]["network"] == "none"
