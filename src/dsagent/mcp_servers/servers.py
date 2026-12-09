"""MCP server definitions. Tools return plain JSON objects (dicts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dsagent.tools.checks import as_dicts
from dsagent.tools.checks import check_metrics as _check_metrics
from dsagent.tools.claims import check_report as _check_report
from dsagent.tools.profiling import profile_dataset as _profile_dataset
from dsagent.tools.stats import significance


def _inside(path: str | Path, root: Path) -> Path:
    """Resolve `path` and refuse anything outside `root` (the server's data root).

    ToolError (not ValueError) so the client sees the reason; MCP hides other messages."""
    p = Path(path).resolve()
    if not p.is_relative_to(root):
        raise ToolError(f"{p} is outside the server's data root {root}")
    return p


def data_server(root: Path) -> MCPServer:
    root = Path(root).resolve()
    srv = MCPServer(
        "dsagent-data",
        instructions=f"Profiling and result checks for tabular ML. Files must be under {root}.",
    )

    @srv.tool()
    def profile_dataset(csv_path: str, target: str) -> dict[str, Any]:
        """Profile a CSV for predicting `target`: task type, column kinds, missing values,
        class balance and warnings (ID-like columns, leakage suspects, duplicates, ...)."""
        return _profile_dataset(pd.read_csv(_inside(csv_path, root)), target)

    @srv.tool()
    def check_metrics(metrics: dict[str, Any], profile: dict[str, Any],
                      plan: dict[str, Any] | None = None,
                      feature_spec: dict[str, Any] | None = None) -> dict[str, Any]:
        """Rule checks on a metrics.json: baselines present, metric fits the task, CV used,
        true best model, no forbidden / excluded / dropped features, overfitting gap."""
        return {"findings": as_dicts(_check_metrics(metrics, profile, plan, feature_spec))}

    @srv.tool()
    def check_report(report: str, metrics: dict[str, Any],
                     profile: dict[str, Any]) -> dict[str, Any]:
        """Claim checks on a written summary: unsupported numbers, significance claims the
        paired test on the fold scores does not support, statements that contradict the
        profile."""
        sig = significance(metrics)
        return {"findings": as_dicts(_check_report(report, metrics, profile,
                                                   significance=sig)),
                "significance": sig}

    @srv.tool()
    def compare_models(metrics: dict[str, Any]) -> dict[str, Any]:
        """Paired test (corrected resampled t-test) of the best model against the baselines,
        from the per-model 'fold_scores' in a metrics.json."""
        sig = significance(metrics)
        if sig is None:
            raise ToolError("metrics need 'best_model', 'higher_is_better' and per-model "
                            "'fold_scores' for the same folds")
        return sig

    return srv


def sandbox_server(root: Path, runner: Any = None) -> MCPServer:
    """`runner` defaults to a SandboxRunner (Docker); tests can pass a fake."""
    root = Path(root).resolve()
    srv = MCPServer(
        "dsagent-sandbox",
        instructions=("Runs Python in a Docker container with no network, CPU/memory/time "
                      f"limits and the data directory (under {root}) mounted read-only at "
                      "/data. Scripts write results to /output."),
    )
    state: dict[str, Any] = {"runner": runner}

    def get_runner():
        if state["runner"] is None:
            from dsagent.sandbox.runner import SandboxRunner
            state["runner"] = SandboxRunner()
        return state["runner"]

    @srv.tool()
    def run_python(code: str, data_dir: str | None = None,
                   timeout_s: int | None = None) -> dict[str, Any]:
        """Run a Python script in the sandbox. Returns exit code, stdout/stderr (truncated),
        timeout / OOM flags, the host output directory, its files and /output/metrics.json
        if the script wrote one."""
        res = get_runner().run(code, data_dir=_inside(data_dir, root) if data_dir else None,
                               timeout_s=timeout_s)
        metrics = None
        mpath = Path(res.output_dir) / "metrics.json"
        if mpath.exists():
            try:
                metrics = json.loads(mpath.read_text())
            except json.JSONDecodeError:
                metrics = None
        return {"exit_code": res.exit_code, "ok": res.ok, "stdout": res.stdout,
                "stderr": res.stderr, "timed_out": res.timed_out, "oom_killed": res.oom_killed,
                "duration_s": res.duration_s, "output_dir": str(res.output_dir),
                "artifacts": res.artifacts, "metrics": metrics}

    @srv.tool()
    def describe_sandbox() -> dict[str, Any]:
        """The sandbox image id and resource limits (for audit records)."""
        describe = getattr(get_runner(), "describe", None)
        return describe() if describe else {"type": type(get_runner()).__name__}

    return srv
