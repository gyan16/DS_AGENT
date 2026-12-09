"""Paired test between models on CV fold scores (weeks 5-6)."""

import math

import pytest

from dsagent.tools.checks import check_metrics
from dsagent.tools.stats import corrected_paired_t, significance


def _metrics(best, linear, hib=True):
    mean = lambda xs: sum(xs) / len(xs)
    return {"metric": "roc_auc" if hib else "rmse", "higher_is_better": hib, "cv_folds": len(best),
            "best_model": "lightgbm",
            "models": {"dummy": {"mean": 0.5 if hib else 9.0,
                                 "fold_scores": [0.5 if hib else 9.0] * len(best)},
                       "linear": {"mean": mean(linear), "fold_scores": linear},
                       "lightgbm": {"mean": mean(best), "fold_scores": best}}}


def test_corrected_test_matches_hand_computation():
    a, b = [0.93, 0.92, 0.94, 0.93, 0.92], [0.90, 0.90, 0.91, 0.90, 0.89]
    r = corrected_paired_t(a, b)
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / 5
    var = sum((x - m) ** 2 for x in d) / 4
    t = m / math.sqrt((1 / 5 + 1 / 4) * var)
    assert r["t"] == pytest.approx(t, abs=1e-3) and r["folds"] == 5
    assert r["mean_diff"] == pytest.approx(0.028)
    assert r["p_value"] < 0.01


def test_consistent_gain_is_significant_noisy_one_is_not():
    clear = significance(_metrics([0.93, 0.92, 0.94, 0.93, 0.92], [0.90, 0.90, 0.91, 0.90, 0.89]))
    assert clear["comparisons"]["lightgbm_vs_linear"]["significant"]
    assert clear["comparisons"]["lightgbm_vs_dummy"]["significant"]
    noisy = significance(_metrics([0.95, 0.88, 0.96, 0.87, 0.94], [0.90, 0.91, 0.89, 0.92, 0.90]))
    assert not noisy["comparisons"]["lightgbm_vs_linear"]["significant"]


def test_lower_is_better_metric_and_missing_folds():
    r = significance(_metrics([1.0, 1.1, 0.9, 1.0, 1.05], [2.0, 2.1, 1.9, 2.0, 2.2], hib=False))
    c = r["comparisons"]["lightgbm_vs_linear"]
    assert c["mean_diff"] > 0 and c["significant"]  # positive = best model is better
    m = _metrics([0.9] * 5, [0.8] * 5)
    del m["models"]["linear"]["fold_scores"]
    assert "lightgbm_vs_linear" not in significance(m)["comparisons"]
    del m["models"]["lightgbm"]["fold_scores"]
    assert significance(m) is None


def test_fold_scores_are_checked():
    profile = {"target": "y", "n_rows": 100, "warnings": [],
               "target_info": {"task_type": "binary"}}
    m = _metrics([0.93, 0.92, 0.94, 0.93, 0.92], [0.90, 0.90, 0.91, 0.90, 0.89])
    m["features_used"], m["feature_importance"] = ["a"], {"a": 1.0}
    assert [f for f in check_metrics(m, profile) if f.severity == "error"] == []
    m["models"]["linear"]["fold_scores"] = [0.9, 0.9]  # wrong number of folds
    m["models"]["lightgbm"]["mean"] = 0.95             # mean does not match its folds
    codes = [f.code for f in check_metrics(m, profile)]
    assert codes.count("BAD_FOLD_SCORES") == 2
    del m["feature_importance"]
    assert "NO_FEATURE_IMPORTANCE" in [f.code for f in check_metrics(m, profile)]
