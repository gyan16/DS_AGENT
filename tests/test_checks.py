"""Rule checks on run results (task 7): unit tests + the fix-and-retry loop."""

import copy

import pandas as pd
import pytest

from dsagent.graph import build_graph
from dsagent.tools.checks import check_code, check_metrics, lift_over_baselines
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
from tests.test_graph import (  # noqa: F401
    CRITIC_OK,
    FEATURES,
    FIXED_CODE,
    PLAN,
    SUMMARY,
    ScriptedLLM,
    csv_path,
    inputs,
)


@pytest.fixture
def profile(csv_path):  # noqa: F811
    return profile_dataset(pd.read_csv(csv_path), "target")


def codes(metrics, profile, plan=None, severity="error", spec=None):
    return {f.code for f in check_metrics(metrics, profile, plan, spec) if f.severity == severity}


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
    flat = {k: {"mean": 0.5, "std": 0.0, "fold_scores": [0.5] * 5}
            for k in ("dummy", "linear", "lightgbm")}
    metrics = m(models=flat, best_model="dummy")
    assert "NO_LIFT" in codes(metrics, profile, severity="warning")
    assert not codes(metrics, profile)


def test_failed_check_sends_code_back(csv_path, tmp_path):  # noqa: F811
    no_baselines = m(models={"lightgbm": {"mean": 0.98, "std": 0.01}}, best_model="lightgbm")
    sandbox = MetricsSandbox(tmp_path, outputs=[no_baselines, VALID_METRICS])
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, FIXED_CODE, CRITIC_OK, SUMMARY])
    final = build_graph(llm, sandbox).invoke(inputs(csv_path))

    assert final["status"] == "done" and final["attempts"] == 2
    first = final["history"][0]
    assert first["ok"] is False
    assert "MISSING_BASELINE" in [c["code"] for c in first["checks"]]
    retry_prompt = llm.prompts[3][-1]["content"]
    assert "failed the automatic checks" in retry_prompt and "MISSING_BASELINE" in retry_prompt
    assert set(final["metrics"]["models"]) == {"dummy", "linear", "lightgbm"}
    # the summary step sees the lift over baselines
    assert "lift_over_baselines" in llm.prompts[5][-1]["content"]


def test_feature_spec_is_enforced(profile):
    spec = {"use_columns": ["mean radius", "mean texture", "mean area"],
            "drop": [{"column": "mean perimeter", "reason": "redundant with radius"}]}
    used_dropped = m(features_used=["mean radius", "mean texture", "mean perimeter"])
    assert "SPEC_VIOLATION" in codes(used_dropped, profile, spec=spec)
    # a spec column that the code silently left out is a warning
    assert "SPEC_UNUSED" in codes(VALID_METRICS, profile, severity="warning", spec=spec)


def test_overfitting_gap_and_missing_train_score(profile):
    overfit = copy.deepcopy(VALID_METRICS)
    overfit["models"]["lightgbm"].update(mean=0.80, train_mean=1.0)
    overfit["models"]["linear"]["mean"] = 0.79
    overfit["best_model"] = "lightgbm"
    assert "OVERFIT_GAP" in codes(overfit, profile, severity="warning")
    no_train = copy.deepcopy(VALID_METRICS)
    del no_train["models"]["linear"]["train_mean"]
    assert "NO_TRAIN_SCORE" in codes(no_train, profile, severity="warning")


def test_unscaled_linear_baseline_is_an_error(profile):
    assert check_code(FIXED_CODE, profile) == []  # make_pipeline(StandardScaler(), ...)
    unscaled = FIXED_CODE.replace("make_pipeline(StandardScaler(), LogisticRegression(",
                                  "make_pipeline(LogisticRegression(")
    unscaled = unscaled.replace("from sklearn.preprocessing import StandardScaler\n", "")
    assert [f.code for f in check_code(unscaled, profile)] == ["LINEAR_UNSCALED"]


def test_duplicates_kept_warning(profile):
    dup_profile = {**profile, "warnings": profile["warnings"] + [
        {"code": "DUPLICATE_ROWS", "severity": "warning", "column": None, "message": "3 rows"}]}
    kept = m(n_rows_used=profile["n_rows"])
    assert "DUPLICATES_KEPT" in codes(kept, dup_profile, severity="warning")
    assert "DUPLICATES_KEPT" not in codes(m(n_rows_used=profile["n_rows"] - 3), dup_profile,
                                          severity="warning")


def test_many_zero_importances_warn(profile):
    fi = {"a_b": 1.2, "c": 0.4, "checking_status": 0.0, "credit_amount": 0.0}
    assert "ZERO_IMPORTANCE" in codes(m(feature_importance=fi), profile, severity="warning")
    fine = {"a_b": 1.2, "c": 0.4, "d": 0.1, "e": 0.0}
    assert "ZERO_IMPORTANCE" not in codes(m(feature_importance=fine), profile, severity="warning")
