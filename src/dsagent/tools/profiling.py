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
IMBALANCE_RATIO = 3         # majority / minority class (3:1 => a constant guess scores 75% accuracy)
LEAK_SCORE = 0.98           # single feature alone predicts the target this well => suspicious
LEAK_SAMPLE_ROWS = 20_000   # cap rows for the leakage check (speed)
REDUNDANT_MAX_LEVELS = 1000  # one-to-one check only for columns with at most this many values
REDUNDANT_CORR = 0.999      # numeric columns this correlated carry the same information
RARE_SHARE = 0.01           # isolated zeros/negatives: at most 1% of rows ...
ZERO_GAP = 0.2              # ... and the smallest positive value is >= 20% of the median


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
        # class_weight="balanced": without it a small tree on imbalanced data predicts the
        # majority class in every leaf and strong features (adult: age, marital-status)
        # scored 0.5, as if useless
        model = DecisionTreeClassifier(max_leaf_nodes=32, min_samples_leaf=5,
                                       class_weight="balanced", random_state=seed)
        scoring, y_enc = "balanced_accuracy", pd.factorize(y)[0]
    scores = {}
    for col in data.columns.drop(target):
        x = _encode_single(data[col])
        try:
            scores[col] = round(float(cross_val_score(model, x, y_enc, cv=3, scoring=scoring).mean()), 4)
        except ValueError:  # e.g. a class with < 3 rows
            continue
    return scores


def redundant_pairs(df: pd.DataFrame, columns: dict[str, dict[str, Any]],
                    exclude: set[str]) -> list[tuple[str, str, str]]:
    """Pairs of columns that carry the same information.

    - one-to-one: every value of A maps to exactly one value of B and back
      (e.g. adult's `education` <-> `education-num`)
    - numeric: |correlation| >= REDUNDANT_CORR
    Returns (col_a, col_b, how).
    """
    usable = [c for c, p in columns.items()
              if c not in exclude and p["kind"] not in ("constant", "empty", "free_text")]
    pairs: list[tuple[str, str, str]] = []
    small = [c for c in usable if 2 <= columns[c]["n_unique"] <= REDUNDANT_MAX_LEVELS]
    for i, a in enumerate(small):
        for b in small[i + 1:]:
            if columns[a]["n_unique"] != columns[b]["n_unique"]:
                continue
            both = df[[a, b]].dropna()
            if len(both) and len(both.drop_duplicates()) == columns[a]["n_unique"]:
                pairs.append((a, b, "one-to-one"))
    numeric = [c for c in usable if columns[c]["kind"] == "numeric"]
    if len(numeric) > 1:
        corr = df[numeric].corr().abs()
        found = {frozenset(p[:2]) for p in pairs}
        for i, a in enumerate(numeric):
            for b in numeric[i + 1:]:
                if corr.loc[a, b] >= REDUNDANT_CORR and frozenset((a, b)) not in found:
                    pairs.append((a, b, f"correlation {corr.loc[a, b]:.4f}"))
    return pairs


def suspicious_values(s: pd.Series) -> str | None:
    """Rare zeros or negatives in an otherwise clearly positive numeric column.

    Typical causes: missing values recorded as 0, sensor/entry errors. Zero-heavy
    columns (counts, capital gains) are left alone: they must be RARE and ISOLATED.
    """
    x = s.dropna()
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x) or x.empty:
        return None
    n = len(x)
    pos = x[x > 0]
    if pos.empty:
        return None
    zeros, negs = int((x == 0).sum()), int((x < 0).sum())
    msgs = []
    if 0 < zeros <= RARE_SHARE * n and pos.min() >= ZERO_GAP * pos.median():
        msgs.append(f"{zeros} rows are 0 while all other values are >= {pos.min():g}")
    if 0 < negs <= RARE_SHARE * n and zeros + len(pos) >= (1 - RARE_SHARE) * n:
        msgs.append(f"{negs} rows are negative in an otherwise non-negative column")
    if not msgs:
        return None
    return "; ".join(msgs) + ". Likely missing values recorded as numbers, or entry errors"


def profile_dataset(df: pd.DataFrame, target: str, seed: int = 0) -> dict[str, Any]:
    if target not in df.columns:
        raise KeyError(f"Target column {target!r} not in dataset")
    n_rows = len(df)
    warnings: list[Warning] = []
    columns = {c: _column_profile(df[c], n_rows) for c in df.columns}
    task = infer_task_type(df[target])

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
            majority_share = counts.max() / counts.sum()
            warnings.append(Warning("CLASS_IMBALANCE", "warning", target,
                                    f"majority/minority = {ratio:.1f}: always guessing the majority "
                                    f"class already scores {majority_share:.0%} accuracy; prefer "
                                    "ROC-AUC / PR-AUC / F1 / balanced accuracy and stratified CV"))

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
        odd = suspicious_values(df[col]) if p["kind"] == "numeric" else None
        if odd:
            warnings.append(Warning("IMPOSSIBLE_VALUES", "warning", col, odd))

    # --- columns that duplicate each other's information
    # --- duplicate rows, ignoring ID-like columns: a row ID makes copies look unique
    # (adult-traps: its customer_id hid adult's 52 duplicate rows)
    ids = [w.column for w in warnings if w.code == "ID_LIKE" and w.column]
    dupes = int(df.drop(columns=ids).duplicated().sum())
    if dupes:
        warnings.append(Warning("DUPLICATE_ROWS", "warning", None,
                                f"{dupes} duplicate rows ({dupes / n_rows:.1%})"
                                + (f" when ID-like columns {ids} are ignored" if ids else "")
                                + "; can inflate CV scores"))

    skip = {target} | {w.column for w in warnings if w.code == "ID_LIKE" and w.column}
    for a, b, how in redundant_pairs(df, columns, skip):
        warnings.append(Warning("REDUNDANT_COLUMNS", "info", b,
                                f"same information as {a!r} ({how}); keep one, duplicates "
                                "double-count in linear models and blur importances"))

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
