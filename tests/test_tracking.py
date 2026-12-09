"""MLflow tracking (weeks 5-6)."""

import json

import mlflow
from typer.testing import CliRunner

from dsagent import cli
from dsagent.config import TrackingSettings
from dsagent.run import execute_run
from dsagent.tracking import flatten, load_records, log_run
from tests.test_agents import NOISY_GAIN
from tests.test_approval import MetricsSandbox
from tests.test_graph import CRITIC_OK, FEATURES, FIXED_CODE, PLAN, SUMMARY, ScriptedLLM, csv_path  # noqa: F401


def _run(csv_path, tmp_path):  # noqa: F811
    return execute_run(data_path=csv_path, target="target", goal="g",
                       llm=ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY]),
                       sandbox=MetricsSandbox(tmp_path, [NOISY_GAIN]), runs_dir=tmp_path / "runs")


def test_flatten_run_record(csv_path, tmp_path):  # noqa: F811
    out = _run(csv_path, tmp_path)
    params, metrics, steps, tags = flatten(json.loads((out.run_dir / "run.json").read_text()))
    assert params["dataset"] == "cancer.csv" and params["best_model"] == "lightgbm"
    assert metrics["lightgbm.mean"] == 0.992 and "p_value.lightgbm_vs_linear" in metrics
    assert metrics["agent.code_attempts"] == 1 and metrics["agent.llm_calls"] == 5
    assert steps["linear.fold"] == [0.98, 0.99, 1.0, 0.99, 0.99]
    assert tags == {"status": "done", "run_id": out.run_id, "dataset": "cancer"}


def test_log_run_to_mlflow_once(csv_path, tmp_path):  # noqa: F811
    out = _run(csv_path, tmp_path)
    settings = TrackingSettings(mlflow_uri=f"sqlite:///{tmp_path / 't.db'}", experiment="e")
    first = log_run(out.run_dir, settings)
    assert log_run(out.run_dir, settings) == first  # idempotent
    run = mlflow.MlflowClient().get_run(first)
    assert run.data.params["metric"] == "roc_auc"
    assert run.data.metrics["lift.vs_linear"] > 0 and run.data.tags["status"] == "done"
    files = {a.path for a in mlflow.MlflowClient().list_artifacts(first)}
    assert {"run.json", "report.md", "llm_log.jsonl", "code"} <= files
    assert "checkpoint.sqlite" not in files
    assert log_run(out.run_dir, TrackingSettings(mlflow_uri="")) is None  # off


def test_runs_command_lists_and_tracks(csv_path, tmp_path):  # noqa: F811
    out = _run(csv_path, tmp_path)
    assert [r["run_id"] for r in load_records(tmp_path / "runs")] == [out.run_id]
    res = CliRunner().invoke(cli.app, ["runs", "--runs-dir", str(tmp_path / "runs"), "--track"],
                             env={"COLUMNS": "250"})
    assert res.exit_code == 0, res.output
    assert out.run_id[:8] in res.output and "Logged 1 run(s)" in res.output
