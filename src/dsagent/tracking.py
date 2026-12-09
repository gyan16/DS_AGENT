"""MLflow tracking of every run (weeks 5-6).

runs/<run_id>/ is the audit record of one run; MLflow is where runs are compared over time:
which model, prompt or config change made the agent better or worse. Each finished run
becomes one MLflow run with

- params    dataset, target, data hash, models used, metric, CV folds, best model, tools
- metrics   every model's CV mean / std / train score (and fold scores as steps), lift over
            the baselines, paired-test p-values, the AutoML gap, and the agent's own costs:
            LLM calls, tokens, code attempts, Critic revisions, unverified report claims
- tags      status, run_id, dataset name
- artifacts the run folder (code, run.json, report.md, llm_log.jsonl), not the checkpoint

The tracking store defaults to a local SQLite file (config `tracking.mlflow_uri`), so nothing
leaves the machine; `mlflow ui --backend-store-uri sqlite:///mlflow.db` browses it.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from dsagent.config import PROJECT_ROOT, TrackingSettings

log = logging.getLogger(__name__)


def _resolve_uri(uri: str) -> str:
    """A relative sqlite path is relative to the project, not to wherever the CLI runs."""
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri[len(prefix):].startswith("/"):
        return prefix + str(PROJECT_ROOT / uri[len(prefix):])
    return uri


def flatten(record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, float],
                                             dict[str, list[float]], dict[str, str]]:
    """(params, metrics, step metrics, tags) for one run.json."""
    m = record.get("metrics") or {}
    llm = record.get("llm") or {}
    data_path = Path((record.get("inputs") or {}).get("data_path") or "")
    params = {
        "dataset": data_path.name, "target": (record.get("inputs") or {}).get("target"),
        "data_sha256": (record.get("data") or {}).get("sha256", "")[:16],
        "primary_model": (llm.get("route") or ["?"])[0], "tools": record.get("tools"),
        "metric": m.get("metric"), "cv_folds": m.get("cv_folds"),
        "best_model": m.get("best_model"), "n_rows_used": m.get("n_rows_used"),
        "n_features": len(m.get("features_used") or []), "seed": record.get("seed"),
    }
    metrics: dict[str, float] = {}
    steps: dict[str, list[float]] = {}
    for name, s in (m.get("models") or {}).items():
        if not isinstance(s, dict):
            continue
        for key in ("mean", "std", "train_mean"):
            if isinstance(s.get(key), (int, float)):
                metrics[f"{name}.{key}"] = float(s[key])
        if isinstance(s.get("fold_scores"), list):
            steps[f"{name}.fold"] = [float(x) for x in s["fold_scores"]]
    for k, v in (record.get("lift_over_baselines") or {}).items():
        metrics[f"lift.{k}"] = float(v)
    for k, c in ((record.get("significance") or {}).get("comparisons") or {}).items():
        metrics[f"p_value.{k}"] = float(c["p_value"])
    vs = record.get("vs_automl") or {}
    if vs.get("comparable"):
        metrics["automl.score"] = float(vs["automl_score"])
        metrics["automl.gap"] = float(vs["gap"])
    reviews = record.get("critic_reviews") or []
    metrics.update({
        "agent.llm_calls": float(llm.get("calls") or 0),
        "agent.llm_tokens": float(llm.get("total_tokens") or 0),
        "agent.rate_limit_wait_s": float(llm.get("rate_limit_wait_s") or 0),
        "agent.code_attempts": float(len(record.get("attempts") or [])),
        "agent.critic_revisions": float(sum(r["decision"] == "revise" for r in reviews)),
        "agent.unverified_claims": float(len(record.get("report_checks") or [])),
    })
    try:
        started = datetime.fromisoformat(record["started_at"])
        finished = datetime.fromisoformat(record["finished_at"])
        metrics["agent.duration_s"] = (finished - started).total_seconds()
    except (KeyError, TypeError, ValueError):
        pass
    tags = {"status": str(record.get("status")), "run_id": str(record.get("run_id")),
            "dataset": data_path.stem}
    return ({k: v for k, v in params.items() if v is not None}, metrics, steps, tags)


def log_run(run_dir: Path, settings: TrackingSettings) -> str | None:
    """Log one run folder to MLflow; returns the MLflow run id (None when tracking is off).

    Idempotent: a run already logged (same dsagent run_id) is not logged twice.
    """
    if not settings.mlflow_uri:
        return None
    import mlflow

    run_dir = Path(run_dir)
    record = json.loads((run_dir / "run.json").read_text())
    mlflow.set_tracking_uri(_resolve_uri(settings.mlflow_uri))
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(settings.experiment)
    exp_id = exp.experiment_id if exp else client.create_experiment(
        settings.experiment, artifact_location=(PROJECT_ROOT / "mlruns").as_uri())
    existing = client.search_runs([exp_id], f"tags.run_id = '{record['run_id']}'")
    if existing:
        return existing[0].info.run_id

    params, metrics, steps, tags = flatten(record)
    with mlflow.start_run(experiment_id=exp_id, run_name=record["run_id"], tags=tags) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        for key, values in steps.items():
            for i, v in enumerate(values):
                mlflow.log_metric(key, v, step=i + 1)
        for f in sorted(run_dir.rglob("*")):
            if f.is_file() and f.suffix != ".sqlite":
                rel = f.parent.relative_to(run_dir)
                mlflow.log_artifact(str(f), artifact_path=None if str(rel) == "." else str(rel))
        return run.info.run_id


def safe_log_run(run_dir: Path, settings: TrackingSettings) -> str | None:
    """Tracking must never fail a run: log and carry on."""
    try:
        return log_run(run_dir, settings)
    except Exception as exc:  # noqa: BLE001
        log.warning("MLflow tracking failed for %s: %s", run_dir, exc)
        return None


def load_records(runs_dir: Path) -> list[dict[str, Any]]:
    """Every run.json under runs_dir, newest first (no MLflow needed)."""
    out = []
    for f in Path(runs_dir).glob("*/run.json"):
        try:
            rec = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        rec["_dir"] = str(f.parent)
        out.append(rec)
    return sorted(out, key=lambda r: r.get("started_at") or "", reverse=True)
