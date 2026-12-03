"""Dataset profiling: the first thing the agent (and later the Critic) looks at.

Runs on the host, not in the sandbox: this is our own trusted code, and its
output is a JSON-serialisable dict the LLM reads.

Every finding is a `Warning` with a stable code, so the Critic and the
benchmark can check for specific problems (e.g. did we flag the planted leak?).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

Severity = Literal["info", "warning", "critical"]
TaskType = Literal["binary", "multiclass", "regression"]

HIGH_MISSING = 0.4          # share of missing values worth flagging
ID_UNIQUE_RATIO = 0.95      # near-unique column => likely an identifier
HIGH_CARDINALITY = 50       # categorical levels before one-hot gets painful
IMBALANCE_RATIO = 10        # majority / minority class
LEAK_SCORE = 0.98           # single feature alone predicts the target this well => suspicious
LEAK_SAMPLE_ROWS = 20_000   # cap rows for the leakage check (speed)


@dataclass
class Warning:
    code: str
    severity: Severity
    column: str | None
    message: str


def _kind(s: pd.Series) -> str:
    """Rough semantic type, more useful to the agent than the pandas dtype."""
    non_null = s.dropna()
    if non_null.empty:
        return "empty"
    if non_null.nunique() == 1:
        return "constant"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    sample = non_null.astype(str).head(500)
    if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.9:
        return "numeric_as_text"
    if pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9:
        return "datetime_as_text"
    if sample.str.len().mean() > 50:
        return "free_text"
    return "categorical"


def infer_task_type(y: pd.Series) -> TaskType:
    y = y.dropna()
    is_number = pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y)
    if is_number and (y.nunique() > 20 or not np.allclose(y, y.round())):
        return "regression"
    return "binary" if y.nunique() == 2 else "multiclass"


def _column_profile(s: pd.Series, n_rows: int) -> dict[str, Any]:
    missing = int(s.isna().sum())
    n_unique = int(s.nunique(dropna=True))
    prof: dict[str, Any] = {
        "dtype": str(s.dtype),
        "kind": _kind(s),
        "missing": missing,
        "missing_pct": round(missing / n_rows, 4) if n_rows else 0.0,
        "n_unique": n_unique,
        "unique_ratio": round(n_unique / max(n_rows - missing, 1), 4),
    }
    if prof["kind"] == "numeric":
        d = s.describe()
        prof["stats"] = {k: round(float(d[k]), 4) for k in ("mean", "std", "min", "max")}
        prof["stats"]["skew"] = round(float(s.skew()), 3) if s.notna().sum() > 2 else None
    else:
        prof["top_values"] = {str(k): int(v) for k, v in s.value_counts().head(5).items()}
    return prof


def _encode_single(s: pd.Series) -> np.ndarray:
    """One column -> numeric 2D array for a tiny tree. NaN gets its own value."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        x = s.astype(float)
        return x.fillna(x.min() - 1 if x.notna().any() else -1).to_numpy().reshape(-1, 1)
    codes = pd.Series(pd.factorize(s.astype("string"))[0])  # NaN -> -1
    return codes.to_numpy().reshape(-1, 1)


def single_feature_scores(df: pd.DataFrame, target: str, task: TaskType, seed: int = 0) -> dict[str, float]:
    """How well each feature ALONE predicts the target (3-fold CV, small tree: <=32 leaves).

    Real-world features rarely do this near-perfectly; when one does, it is very often
    leakage (a field recorded after the outcome, or a copy/encoding of the target).
    """
    data = df[df[target].notna()]
    if len(data) > LEAK_SAMPLE_ROWS:
        data = data.sample(LEAK_SAMPLE_ROWS, random_state=seed)
    y = data[target]
    if task == "regression":
        model, scoring, y_enc = DecisionTreeRegressor(max_leaf_nodes=32, min_samples_leaf=5, random_state=seed), "r2", y
    else:
        model = DecisionTreeClassifier(max_leaf_nodes=32, min_samples_leaf=5, random_state=seed)
        scoring, y_enc = "balanced_accuracy", pd.factorize(y)[0]
    scores = {}
    for col in data.columns.drop(target):
        x = _encode_single(data[col])
        try:
            scores[col] = round(float(cross_val_score(model, x, y_enc, cv=3, scoring=scoring).mean()), 4)
        except ValueError:  # e.g. a class with < 3 rows
            continue
    return scores


def profile_dataset(df: pd.DataFrame, target: str, seed: int = 0) -> dict[str, Any]:
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not in dataset")
    n_rows = len(df)
    warnings: list[Warning] = []
    columns = {c: _column_profile(df[c], n_rows) for c in df.columns}
    task = infer_task_type(df[target])

    # --- dataset level
    dupes = int(df.duplicated().sum())
    if dupes:
        warnings.append(Warning("DUPLICATE_ROWS", "warning", None,
                                f"{dupes} duplicate rows ({dupes / n_rows:.1%}); can inflate CV scores"))

    # --- target
    y = df[target]
    target_info: dict[str, Any] = {"task_type": task, "missing": int(y.isna().sum())}
    if target_info["missing"]:
        warnings.append(Warning("TARGET_MISSING", "warning", target,
                                f"{target_info['missing']} rows have no target; drop them before training"))
    if task != "regression":
        counts = y.value_counts()
        target_info["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        ratio = counts.max() / counts.min()
        target_info["imbalance_ratio"] = round(float(ratio), 2)
        if ratio >= IMBALANCE_RATIO:
            warnings.append(Warning("CLASS_IMBALANCE", "warning", target,
                                    f"majority/minority = {ratio:.1f}; accuracy is a misleading metric, "
                                    "prefer ROC-AUC / PR-AUC / F1 and stratified CV"))

    # --- features
    target_words = {w for w in re.split(r"[^a-z0-9]+", target.lower()) if len(w) > 2}
    for col, p in columns.items():
        if col == target:
            continue
        if p["kind"] in ("constant", "empty"):
            warnings.append(Warning("CONSTANT", "info", col, "no information; drop"))
        if p["missing_pct"] >= HIGH_MISSING:
            warnings.append(Warning("HIGH_MISSING", "warning", col,
                                    f"{p['missing_pct']:.0%} missing; consider a missing-indicator or dropping"))
        id_like = (p["unique_ratio"] >= ID_UNIQUE_RATIO and n_rows > 50
                   and p["kind"] in ("numeric", "categorical", "numeric_as_text")
                   and not (p["kind"] == "numeric" and df[col].dtype.kind == "f"))
        if id_like:
            warnings.append(Warning("ID_LIKE", "warning", col,
                                    "almost every value is unique; likely an identifier, exclude from features"))
        if p["kind"] == "categorical" and p["n_unique"] > HIGH_CARDINALITY and not id_like:
            warnings.append(Warning("HIGH_CARDINALITY", "info", col,
                                    f"{p['n_unique']} levels; use target/ordinal encoding, not one-hot"))
        if p["kind"] in ("numeric_as_text", "datetime_as_text"):
            warnings.append(Warning("TYPE_MISMATCH", "info", col,
                                    f"stored as text but looks like {p['kind'].split('_')[0]}; parse it"))
        col_words = set(re.split(r"[^a-z0-9]+", col.lower()))
        if target_words & col_words:
            warnings.append(Warning("LEAKAGE_NAME", "warning", col,
                                    f"name overlaps the target {target!r}; check it is known before the outcome"))

    # --- leakage: one feature predicting the target almost perfectly
    scores = single_feature_scores(df, target, task, seed)
    for col, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        if score >= LEAK_SCORE:
            warnings.append(Warning("LEAKAGE_SUSPECT", "critical", col,
                                    f"this feature alone scores {score:.3f} on the target; "
                                    "very likely leakage. Verify before using it"))

    return {
        "n_rows": n_rows,
        "n_cols": df.shape[1],
        "target": target,
        "target_info": target_info,
        "columns": columns,
        "single_feature_scores": dict(sorted(scores.items(), key=lambda kv: -kv[1])[:10]),
        "warnings": [asdict(w) for w in warnings],
    }


def warning_codes(profile: dict[str, Any], column: str | None = None) -> set[str]:
    return {w["code"] for w in profile["warnings"] if column is None or w["column"] == column}
