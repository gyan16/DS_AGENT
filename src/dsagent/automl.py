"""AutoGluon reference baseline (weeks 5-6): how good is "good"?

The agent's lift over its own baselines says little about whether it did well: every
reasonable pipeline gets ~0.93 ROC-AUC on adult. A strong AutoML system run on the same data
gives a reference point, so a run can be judged by its gap to AutoML.

- The script is fixed (written here, not by an LLM) and runs in its own image
  (sandbox/automl/Dockerfile) with the same isolation as the agent's sandbox: no network,
  read-only data, CPU / memory / time limits.
- Same evaluation as the agent's contract: the same metric, 5-fold (stratified for
  classification) CV with shuffle and random_state=42, scored with scikit-learn on each
  held-out fold. AutoGluon only ever sees the training part of each fold.
- Same data rules: columns the profile forces out (ID-like, leakage-suspect, constant) are
  dropped, and exact duplicates are dropped when the profile flagged them. The reference does
  NOT follow the agent's plan or feature spec: it is an independent reference.
- Results are cached by (data hash, target, metric, settings), so repeated evaluation runs on
  the same dataset do not pay for AutoML again.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

from dsagent.agents.features import FORCED_DROP_CODES
from dsagent.sandbox.runner import SandboxResult

IMAGE = "dsagent-automl:0.1"
DOCKERFILE_DIR = Path(__file__).parent / "sandbox" / "automl"
CV_FOLDS = 5
SEED = 42

# our metric name -> AutoGluon eval_metric (what AutoGluon optimises; scoring is ours)
AG_METRICS = {
    "roc_auc": "roc_auc", "pr_auc": "average_precision", "average_precision": "average_precision",
    "f1": "f1", "f1_macro": "f1_macro", "f1_weighted": "f1_weighted",
    "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy", "log_loss": "log_loss",
    "r2": "r2", "rmse": "root_mean_squared_error", "mse": "mean_squared_error",
    "mae": "mean_absolute_error", "mape": "mean_absolute_error",
}
DEFAULT_METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "r2"}
HIGHER_IS_BETTER = {"log_loss": False, "rmse": False, "mse": False, "mae": False, "mape": False}


class Runner(Protocol):
    def run(self, code: str, data_dir: Path | None = None,
            timeout_s: int | None = None) -> SandboxResult: ...


def make_runner(*, memory: str = "4g", cpus: float = 2, workspace: Path | None = None):
    from dsagent.sandbox.runner import SandboxRunner

    return SandboxRunner(image=IMAGE, memory=memory, cpus=cpus, pids_limit=512,
                         workspace=workspace, dockerfile_dir=DOCKERFILE_DIR)


def reference_config(profile: dict[str, Any], data_file: str, metric: str | None,
                     time_limit_s: int = 60, presets: str = "medium_quality",
                     extra_drops: Any = ()) -> dict[str, Any]:
    from dsagent.tools.checks import _norm_metric

    task = profile["target_info"]["task_type"]
    task = "regression" if task == "regression" else ("binary" if task == "binary"
                                                      else "multiclass")
    base = _norm_metric(metric)[0] if metric else ""
    if base.startswith("roc_auc") and task == "multiclass":
        base = "roc_auc_ovr"
    if base not in AG_METRICS and base != "roc_auc_ovr":
        base = DEFAULT_METRIC[task]
    warnings = profile.get("warnings", [])
    drops = sorted({w["column"] for w in warnings
                    if w["code"] in FORCED_DROP_CODES and w.get("column")} | set(extra_drops))
    return {
        "file": data_file, "target": profile["target"], "task": task, "metric": base,
        "ag_metric": AG_METRICS.get(base, "log_loss"),
        "higher_is_better": HIGHER_IS_BETTER.get(base, True),
        "drop_columns": drops,
        "drop_duplicates": any(w["code"] == "DUPLICATE_ROWS" for w in warnings),
        "folds": CV_FOLDS, "seed": SEED, "time_limit": time_limit_s, "presets": presets,
    }


SCRIPT = r'''
import json, shutil, time
import numpy as np, pandas as pd
from sklearn import metrics as M
from sklearn.model_selection import KFold, StratifiedKFold
from autogluon.tabular import TabularPredictor

CFG = json.loads(__CFG__)
t0 = time.time()
df = pd.read_csv("/data/" + CFG["file"])
target, task, metric = CFG["target"], CFG["task"], CFG["metric"]
df = df[df[target].notna()]
df = df.drop(columns=[c for c in CFG["drop_columns"] if c in df.columns])
if CFG["drop_duplicates"]:  # after dropping ID columns, which make copies look unique
    df = df.drop_duplicates()
df = df.reset_index(drop=True)
y = df[target]
pos = y.value_counts().idxmin() if task == "binary" else None  # minority class = positive

def score(y_true, pred, proba):
    if metric == "roc_auc":
        return M.roc_auc_score(y_true == pos, proba[pos])
    if metric == "roc_auc_ovr":
        return M.roc_auc_score(y_true, proba[sorted(proba.columns)], multi_class="ovr",
                               labels=sorted(proba.columns))
    if metric in ("pr_auc", "average_precision"):
        return M.average_precision_score(y_true == pos, proba[pos])
    if metric == "f1":
        return M.f1_score(y_true == pos, pred == pos)
    if metric in ("f1_macro", "f1_weighted"):
        return M.f1_score(y_true, pred, average=metric.split("_")[1])
    if metric == "balanced_accuracy":
        return M.balanced_accuracy_score(y_true, pred)
    if metric == "accuracy":
        return M.accuracy_score(y_true, pred)
    if metric == "log_loss":
        return M.log_loss(y_true, proba[list(proba.columns)], labels=list(proba.columns))
    if metric == "r2":
        return M.r2_score(y_true, pred)
    if metric == "rmse":
        return M.root_mean_squared_error(y_true, pred)
    if metric == "mse":
        return M.mean_squared_error(y_true, pred)
    if metric == "mae":
        return M.mean_absolute_error(y_true, pred)
    if metric == "mape":
        return M.mean_absolute_percentage_error(y_true, pred)
    raise ValueError(metric)

if task == "regression":
    splits = KFold(CFG["folds"], shuffle=True, random_state=CFG["seed"]).split(df)
else:
    splits = StratifiedKFold(CFG["folds"], shuffle=True, random_state=CFG["seed"]).split(df, y)
folds, best_models = [], []
for k, (tr, te) in enumerate(splits):
    # model files go to /output (host disk), not /tmp (a small in-memory disk), and are
    # deleted after each fold
    work = f"/output/ag_{k}"
    predictor = TabularPredictor(label=target, eval_metric=CFG["ag_metric"],
                                 problem_type=task, path=work, verbosity=0)
    predictor.fit(df.iloc[tr], time_limit=CFG["time_limit"], presets=CFG["presets"])
    test = df.iloc[te]
    X_test = test.drop(columns=[target])
    pred = predictor.predict(X_test)
    proba = predictor.predict_proba(X_test) if task != "regression" else None
    s = float(score(test[target], pred, proba))
    folds.append(s)
    best_models.append(predictor.model_best)
    print(f"fold {k + 1}: {metric}={s:.4f} best={predictor.model_best}", flush=True)
    del predictor
    shutil.rmtree(work, ignore_errors=True)

json.dump({"metric": metric, "higher_is_better": CFG["higher_is_better"],
           "cv_folds": CFG["folds"], "mean": float(np.mean(folds)), "std": float(np.std(folds)),
           "fold_scores": folds, "best_models": best_models, "n_rows_used": len(df),
           "dropped_columns": CFG["drop_columns"], "config": CFG,
           "duration_s": round(time.time() - t0, 1)},
          open("/output/automl.json", "w"), indent=1)
'''


def build_script(cfg: dict[str, Any]) -> str:
    return SCRIPT.replace("__CFG__", repr(json.dumps(cfg)))


def cache_key(data_sha256: str, cfg: dict[str, Any]) -> str:
    return hashlib.sha256((data_sha256 + json.dumps(cfg, sort_keys=True)).encode()).hexdigest()[:16]


def run_reference(data_path: Path, profile: dict[str, Any], metric: str | None, runner: Runner,
                  *, data_sha256: str, cache_dir: Path | None = None,
                  time_limit_s: int = 60, presets: str = "medium_quality",
                  extra_drops: Any = ()) -> dict[str, Any]:
    """AutoML score on the data; {"error": ...} if it could not be computed.

    extra_drops: columns to drop besides the profiler's forced ones. The evaluation passes the
    planted traps, so a leak only judgment catches does not inflate the reference."""
    data_path = Path(data_path)
    cfg = reference_config(profile, data_path.name, metric, time_limit_s, presets, extra_drops)
    cached = None
    if cache_dir:
        cached = Path(cache_dir) / f"{cache_key(data_sha256, cfg)}.json"
        if cached.exists():
            return {**json.loads(cached.read_text()), "cached": True}
    # each fold: fit time + inference + process start; generous because a timeout wastes all
    timeout = CV_FOLDS * (time_limit_s + 60) + 120
    res = runner.run(build_script(cfg), data_dir=data_path.parent, timeout_s=timeout)
    out = res.output_dir / "automl.json"
    if not res.ok or not out.exists():
        return {"error": res.for_llm()[-2000:], "config": cfg}
    result = json.loads(out.read_text())
    if cached:
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(result, indent=1))
    return {**result, "cached": False}


def compare(metrics: dict[str, Any] | None, reference: dict[str, Any] | None) -> dict[str, Any] | None:
    """The agent's best model against the AutoML reference (positive gap = AutoML better)."""
    if not metrics or not reference or "mean" not in reference:
        return None
    from dsagent.tools.checks import _norm_metric

    best = metrics.get("best_model")
    models = metrics.get("models") or {}
    if best not in models or _norm_metric(str(metrics.get("metric")))[0] != reference["metric"]:
        return {"comparable": False,
                "reason": f"agent metric {metrics.get('metric')!r} vs AutoML "
                          f"{reference['metric']!r}"}
    sign = 1 if reference["higher_is_better"] else -1
    agent = models[best]["mean"]
    gap = sign * (reference["mean"] - agent)
    return {"comparable": True, "metric": reference["metric"], "agent_best": best,
            "agent_score": round(agent, 6), "automl_score": round(reference["mean"], 6),
            "automl_std": round(reference["std"], 6),
            "gap": round(gap, 6),  # > 0: AutoML is better than the agent
            "within_automl_noise": abs(gap) <= reference["std"]}
