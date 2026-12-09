"""Rule-based checks on the metrics a run produced (task 7).

This is the deterministic first layer of the Critic: cheap, exact checks that
run after every execution. "error" findings send the code back to be fixed;
"warning" findings are recorded in the run. The LLM Critic (weeks 3-4) builds
on top of these, it does not replace them.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

REQUIRED_MODELS = ("dummy", "linear", "lightgbm")

# metric name -> (higher_is_better, task family)
KNOWN_METRICS: dict[str, tuple[bool, str]] = {
    "roc_auc": (True, "classification"), "roc_auc_ovr": (True, "classification"),
    "roc_auc_ovr_weighted": (True, "classification"),
    "pr_auc": (True, "classification"), "average_precision": (True, "classification"),
    "f1": (True, "classification"), "f1_macro": (True, "classification"),
    "f1_weighted": (True, "classification"), "balanced_accuracy": (True, "classification"),
    "accuracy": (True, "classification"), "log_loss": (False, "classification"),
    "r2": (True, "regression"), "rmse": (False, "regression"), "mae": (False, "regression"),
    "mse": (False, "regression"), "mape": (False, "regression"),
}


@dataclass
class Finding:
    code: str
    severity: Literal["error", "warning"]
    message: str


def _norm_metric(name: str) -> tuple[str, bool]:
    """'neg_root_mean_squared_error' -> ('rmse', negated=True)."""
    n = name.lower().strip()
    negated = n.startswith("neg_")
    n = n.removeprefix("neg_")
    aliases = {"root_mean_squared_error": "rmse", "mean_absolute_error": "mae",
               "mean_squared_error": "mse", "mean_absolute_percentage_error": "mape",
               "auc": "roc_auc", "auprc": "pr_auc", "logloss": "log_loss"}
    return aliases.get(n, n), negated


# Bounded "higher is better" metrics where a train-vs-CV gap is comparable across datasets.
BOUNDED_METRICS = {"roc_auc", "roc_auc_ovr", "roc_auc_ovr_weighted", "pr_auc", "average_precision",
                   "f1", "f1_macro", "f1_weighted", "balanced_accuracy", "accuracy", "r2"}
OVERFIT_GAP = 0.10  # train score this far above the CV score -> warning


def check_metrics(metrics: dict[str, Any], profile: dict[str, Any],
                  plan: dict[str, Any] | None = None,
                  feature_spec: dict[str, Any] | None = None) -> list[Finding]:
    out: list[Finding] = []

    def err(code: str, msg: str) -> None:
        out.append(Finding(code, "error", msg))

    def warn(code: str, msg: str) -> None:
        out.append(Finding(code, "warning", msg))

    # --- shape of metrics.json
    models = metrics.get("models")
    if not isinstance(models, dict) or not models:
        err("NO_MODELS", "metrics.json has no 'models' results")
        return out
    for name, s in models.items():
        mean = s.get("mean") if isinstance(s, dict) else None
        if not isinstance(mean, (int, float)) or not math.isfinite(mean):
            err("BAD_SCORE", f"model {name!r} has no finite 'mean' score")
    if any(f.code == "BAD_SCORE" for f in out):
        return out
    folds = metrics.get("cv_folds")
    if not isinstance(folds, int) or folds < 2:
        err("NO_CV", "cv_folds must be an integer >= 2: scores must come from cross-validation")

    # --- per-fold scores (needed for the paired test between models, tools/stats.py)
    if isinstance(folds, int):
        for name in [m for m in REQUIRED_MODELS if m in models]:
            fs = models[name].get("fold_scores")
            if not isinstance(fs, list) or len(fs) != folds or not all(
                    isinstance(x, (int, float)) and math.isfinite(x) for x in fs):
                err("BAD_FOLD_SCORES", f"model {name!r} needs 'fold_scores': its {folds} "
                                       "per-fold CV scores, in split order")
            elif abs(sum(fs) / len(fs) - models[name]["mean"]) > 1e-3:
                err("BAD_FOLD_SCORES", f"model {name!r}: the mean of fold_scores "
                                       f"({sum(fs) / len(fs):.4f}) is not its 'mean' "
                                       f"({models[name]['mean']:.4f})")

    # --- what drives the best model (optional, so a missing one only warns)
    fi = metrics.get("feature_importance")
    if fi is None:
        warn("NO_FEATURE_IMPORTANCE", "no feature_importance: the report cannot say what "
                                      "drives the predictions")
    elif not isinstance(fi, dict) or not fi or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in fi.values()):
        warn("BAD_FEATURE_IMPORTANCE", "feature_importance must map feature names to numbers")
    elif str(metrics.get("best_model", "")).lower() != "dummy":
        # a fitted model almost never gives a used column exactly zero weight; many exact zeros
        # usually mean one-hot names were mapped back wrongly (e.g. split on "_")
        zeros = sorted(k for k, v in fi.items() if v == 0)
        if len(fi) >= 3 and len(zeros) * 3 >= len(fi):
            warn("ZERO_IMPORTANCE", f"{len(zeros)} of {len(fi)} columns have importance exactly "
                                    f"0 ({', '.join(zeros[:5])}...): check how encoded feature "
                                    "names are mapped back to source columns")

    # --- baselines
    missing = [m for m in REQUIRED_MODELS if m not in models]
    if missing:
        err("MISSING_BASELINE",
            f"models {missing} are missing; 'models' must contain keys {list(REQUIRED_MODELS)}")

    # --- metric fits the task and its direction is right
    task = profile["target_info"]["task_type"]
    family = "regression" if task == "regression" else "classification"
    metric_name = str(metrics.get("metric", ""))
    base, negated = _norm_metric(metric_name)
    hib = metrics.get("higher_is_better")
    if base in KNOWN_METRICS:
        expected_hib, metric_family = KNOWN_METRICS[base]
        if negated:
            expected_hib = True  # sklearn neg_* scores: higher (closer to 0) is better
        if metric_family != family:
            err("WRONG_METRIC_TYPE", f"metric {metric_name!r} is a {metric_family} metric "
                                     f"but the task is {task}")
        if hib is not expected_hib:
            err("WRONG_DIRECTION", f"higher_is_better should be {expected_hib} for {metric_name!r}")
    else:
        warn("UNKNOWN_METRIC", f"metric {metric_name!r} is not in the known list; "
                               "direction not verified")
    warning_codes = {w["code"] for w in profile["warnings"]}
    if base == "accuracy" and "CLASS_IMBALANCE" in warning_codes:
        err("METRIC_UNFIT", "accuracy on an imbalanced target is misleading; "
                            "use roc_auc, pr_auc, f1 or balanced_accuracy")

    # --- best model is really the best
    if isinstance(hib, bool):
        pick = max if hib else min
        true_best = pick(models, key=lambda k: models[k]["mean"])
        best = metrics.get("best_model")
        if best not in models:
            err("BAD_BEST_MODEL", f"best_model {best!r} is not one of the models")
        elif models[best]["mean"] != models[true_best]["mean"]:
            err("BAD_BEST_MODEL", f"best_model is {best!r} but {true_best!r} scores better")

        # --- does anything beat the dummy baseline?
        if "dummy" in models and len(models) > 1:
            d = models["dummy"]["mean"]
            others = [v["mean"] for k, v in models.items() if k != "dummy"]
            beats = any((m > d) if hib else (m < d) for m in others)
            if not beats:
                warn("NO_LIFT", "no model beats the dummy baseline; the features may carry "
                                "no signal, or the pipeline is broken")

    # --- forbidden features
    features = metrics.get("features_used")
    if not isinstance(features, list):
        err("NO_FEATURE_LIST", "metrics.json must list 'features_used'")
    else:
        target = profile["target"]
        if target in features:
            err("TARGET_AS_FEATURE", f"the target {target!r} is in features_used")
        flagged = {w["column"]: w["code"] for w in profile["warnings"]
                   if w["code"] in ("LEAKAGE_SUSPECT", "ID_LIKE") and w["column"]}
        for col in features:
            if col in flagged:
                err("FORBIDDEN_FEATURE", f"{col!r} was used but the profile flagged it "
                                         f"{flagged[col]}; exclude it")
        excluded = set((plan or {}).get("exclude_columns") or [])
        for col in sorted(excluded & set(features)):
            err("PLAN_VIOLATION", f"{col!r} is in the plan's exclude_columns but was used")
        if feature_spec:
            dropped = {d["column"] for d in feature_spec.get("drop", [])}
            for col in sorted((dropped & set(features)) - excluded):
                err("SPEC_VIOLATION", f"{col!r} is dropped in the feature spec but was used")
            unused = [c for c in feature_spec.get("use_columns", []) if c not in features]
            if unused:
                warn("SPEC_UNUSED", f"feature spec columns not in features_used: {unused}")

    # --- overfitting: train score far above the CV score
    if base in BOUNDED_METRICS and hib is True:
        gaps = {k: v["train_mean"] - v["mean"] for k, v in models.items()
                if isinstance(v.get("train_mean"), (int, float)) and k != "dummy"}
        for name, gap in gaps.items():
            if gap > OVERFIT_GAP:
                warn("OVERFIT_GAP", f"{name}: train {models[name]['train_mean']:.3f} vs CV "
                                    f"{models[name]['mean']:.3f} (gap {gap:.3f}); likely overfitting")
        best = metrics.get("best_model")
        if best in models and best != "dummy" and "train_mean" not in models[best]:
            warn("NO_TRAIN_SCORE", f"no train_mean for {best!r}: overfitting cannot be checked")

    n_used, n_rows = metrics.get("n_rows_used"), profile["n_rows"]
    if isinstance(n_used, int) and n_used > n_rows:
        err("ROW_COUNT", f"n_rows_used={n_used} is more than the dataset's {n_rows} rows")
    if "DUPLICATE_ROWS" in warning_codes and n_used == n_rows:
        warn("DUPLICATES_KEPT", "the profile found duplicate rows but every row was used; "
                                "copies can land in both train and validation folds")
    return out


_SCALER = re.compile(r"StandardScaler|MinMaxScaler|RobustScaler|MaxAbsScaler|Normalizer\(|"
                     r"QuantileTransformer|PowerTransformer|\bscale\(")
_LINEAR = re.compile(r"LogisticRegression|RidgeClassifier|\bRidge\(|LinearRegression|"
                     r"\bLasso\(|ElasticNet|SGDClassifier|SGDRegressor")


def check_code(code: str, profile: dict[str, Any]) -> list[Finding]:
    """Static checks on the script itself, for contract rules the metrics can't show.

    LINEAR_UNSCALED: the linear baseline must scale numeric features. Unscaled features with
    very different ranges cripple a linear model, which makes every other model's lift over
    it look bigger than it is (found on the adult run of 2026-12-04: 0.887 vs 0.905).
    """
    out: list[Finding] = []
    numeric = [c for c, p in profile.get("columns", {}).items()
               if p.get("kind") == "numeric" and c != profile.get("target")]
    if numeric and _LINEAR.search(code) and not _SCALER.search(code):
        out.append(Finding("LINEAR_UNSCALED", "error",
                           "the linear baseline has no scaling step (e.g. StandardScaler) for "
                           f"numeric features such as {numeric[:3]}; an unscaled baseline is "
                           "artificially weak and inflates the lift of other models"))
    return out


def lift_over_baselines(metrics: dict[str, Any]) -> dict[str, float] | None:
    """Best model's improvement over each baseline, in the metric's own units (positive = better)."""
    models, hib, best = metrics.get("models", {}), metrics.get("higher_is_better"), \
        metrics.get("best_model")
    if best not in models or not isinstance(hib, bool):
        return None
    sign = 1 if hib else -1
    return {f"vs_{b}": round(sign * (models[best]["mean"] - models[b]["mean"]), 6)
            for b in ("dummy", "linear") if b in models}


def findings_text(findings: list[Finding]) -> str:
    return "\n".join(f"- [{f.severity}] {f.code}: {f.message}" for f in findings)


def as_dicts(findings: list[Finding]) -> list[dict[str, str]]:
    return [asdict(f) for f in findings]
