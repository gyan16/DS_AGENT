"""Rule checks on run results (task 7): unit tests + the fix-and-retry loop."""

import copy

import pandas as pd
import pytest

from dsagent.graph import build_graph
from dsagent.tools.checks import check_metrics, lift_over_baselines
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
from tests.test_graph import FIXED_CODE, PLAN, SUMMARY, ScriptedLLM, csv_path, inputs  # noqa: F401


@pytest.fixture
def profile(csv_path):  # noqa: F811
    return profile_dataset(pd.read_csv(csv_path), "target")


def codes(metrics, profile, plan=None, severity="error"):
    return {f.code for f in check_metrics(metrics, profile, plan) if f.severity == severity}


def m(**changes):
    out = copy.deepcopy(VALID_METRICS)
    out.update(changes)
    return out


def test_valid_metrics_pass(profile):
    assert check_metrics(VALID_METRICS, profile) == []
    assert lift_over_baselines(VALID_METRICS) == {"vs_dummy": 0.49, "vs_linear": 0.0}


def test_missing_baseline(profile):
    metrics = m(models={"lightgbm": {"mean": 0.98, "std": 0.01}}, best_model="lightgbm")
    assert "MISSING_BASELINE" in codes(metrics, profile)


def test_metric_must_fit_task_and_direction(profile):
    assert "WRONG_METRIC_TYPE" in codes(m(metric="rmse", higher_is_better=False), profile)
    assert "WRONG_DIRECTION" in codes(m(higher_is_better=False), profile)
    # sklearn's negated scorer names are understood
    assert not codes(m(metric="neg_log_loss"), profile)


def test_accuracy_rejected_on_imbalanced_target(profile):
    profile["warnings"].append({"code": "CLASS_IMBALANCE", "severity": "warning",
                                "column": "target", "message": ""})
    assert "METRIC_UNFIT" in codes(m(metric="accuracy"), profile)


def test_best_model_must_really_be_best(profile):
    assert "BAD_BEST_MODEL" in codes(m(best_model="lightgbm"), profile)
    assert "BAD_BEST_MODEL" in codes(m(best_model="xgboost"), profile)


def test_no_cv_and_bad_scores(profile):
    assert "NO_CV" in codes(m(cv_folds=1), profile)
    nan_model = m(models={**VALID_METRICS["models"], "linear": {"mean": float("nan")}})
    assert "BAD_SCORE" in codes(nan_model, profile)


def test_forbidden_features(profile):
    profile["warnings"].append({"code": "LEAKAGE_SUSPECT", "severity": "critical",
                                "column": "diagnosis_code", "message": ""})
    used = ["mean radius", "diagnosis_code", "target"]
    found = codes(m(features_used=used), profile)
    assert {"FORBIDDEN_FEATURE", "TARGET_AS_FEATURE"} <= found
    plan = {"exclude_columns": ["mean radius"]}
    assert "PLAN_VIOLATION" in codes(m(), profile, plan)


def test_no_lift_is_a_warning(profile):
    flat = {k: {"mean": 0.5, "std": 0.0} for k in ("dummy", "linear", "lightgbm")}
    metrics = m(models=flat, best_model="dummy")
    assert "NO_LIFT" in codes(metrics, profile, severity="warning")
    assert not codes(metrics, profile)


def test_failed_check_sends_code_back(csv_path, tmp_path):  # noqa: F811
    no_baselines = m(models={"lightgbm": {"mean": 0.98, "std": 0.01}}, best_model="lightgbm")
    sandbox = MetricsSandbox(tmp_path, outputs=[no_baselines, VALID_METRICS])
    llm = ScriptedLLM([PLAN, FIXED_CODE, FIXED_CODE, SUMMARY])
    final = build_graph(llm, sandbox).invoke(inputs(csv_path))

    assert final["status"] == "done" and final["attempts"] == 2
    first = final["history"][0]
    assert first["ok"] is False and first["checks"][0]["code"] == "MISSING_BASELINE"
    retry_prompt = llm.prompts[2][-1]["content"]
    assert "failed the automatic checks" in retry_prompt and "MISSING_BASELINE" in retry_prompt
    assert set(final["metrics"]["models"]) == {"dummy", "linear", "lightgbm"}
    # the summary step sees the lift over baselines
    assert "lift_over_baselines" in llm.prompts[3][-1]["content"]
