"""Profiling tests on offline data: sklearn's bundled datasets plus planted problems.

These planted problems are a small preview of the week 5-6 benchmark
("does the system catch an injected leaky feature?").
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

from dsagent.tools.profiling import infer_task_type, profile_dataset, warning_codes


@pytest.fixture
def cancer() -> pd.DataFrame:
    return load_breast_cancer(as_frame=True).frame  # target: 0/1


@pytest.fixture
def diabetes() -> pd.DataFrame:
    return load_diabetes(as_frame=True).frame  # target: continuous


def test_task_types(cancer, diabetes):
    assert infer_task_type(cancer["target"]) == "binary"
    assert infer_task_type(diabetes["target"]) == "regression"
    assert infer_task_type(pd.Series(["a", "b", "c", "a"])) == "multiclass"


def test_clean_dataset_has_no_critical_warnings(cancer):
    prof = profile_dataset(cancer, "target")
    assert prof["target_info"]["task_type"] == "binary"
    assert not [w for w in prof["warnings"] if w["severity"] == "critical"]
    json.dumps(prof)  # must be serialisable for the LLM / run record


def test_planted_leak_is_flagged(cancer):
    rng = np.random.default_rng(0)
    df = cancer.copy()
    # e.g. "diagnosis_code" recorded after diagnosis: a noisy copy of the label
    df["diagnosis_code"] = df["target"] * 10 + rng.integers(0, 3, len(df))
    prof = profile_dataset(df, "target")
    assert "LEAKAGE_SUSPECT" in warning_codes(prof, "diagnosis_code")
    assert "LEAKAGE_SUSPECT" not in warning_codes(prof, "mean radius")


def test_planted_leak_regression(diabetes):
    df = diabetes.copy()
    df["target_rounded"] = df["target"].round(-1)
    prof = profile_dataset(df, "target")
    codes = warning_codes(prof, "target_rounded")
    assert {"LEAKAGE_SUSPECT", "LEAKAGE_NAME"} <= codes


def test_messy_business_data():
    rng = np.random.default_rng(1)
    n = 500
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "age": rng.integers(18, 80, n).astype(float),
        "income": np.where(rng.random(n) < 0.5, np.nan, rng.normal(50_000, 10_000, n)),
        "country": "US",
        "signup_date": pd.date_range("2024-01-01", periods=n).astype(str),
        "zip": rng.integers(10_000, 99_999, n).astype(str),
        "churned": np.where(rng.random(n) < 0.05, 1, 0),
    })
    df = pd.concat([df, df.head(10)], ignore_index=True)
    prof = profile_dataset(df, "churned")
    codes = warning_codes(prof)
    assert "ID_LIKE" in warning_codes(prof, "customer_id")
    assert "HIGH_MISSING" in warning_codes(prof, "income")
    assert "CONSTANT" in warning_codes(prof, "country")
    assert "TYPE_MISMATCH" in warning_codes(prof, "signup_date")
    assert {"DUPLICATE_ROWS", "CLASS_IMBALANCE"} <= codes
    assert "ID_LIKE" not in warning_codes(prof, "age")


def test_missing_target_column(cancer):
    with pytest.raises(KeyError):
        profile_dataset(cancer, "nope")


# ---- checks added after profiling the real OpenML datasets ---------------------------

def test_moderate_imbalance_is_flagged():
    # adult-like 76/24 split (3.2:1): accuracy of always guessing the majority = 76%
    y = np.array([0] * 760 + [1] * 240)
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(size=1000), "y": y})
    prof = profile_dataset(df, "y")
    assert "CLASS_IMBALANCE" in warning_codes(prof, "y")
    msg = next(w["message"] for w in prof["warnings"] if w["code"] == "CLASS_IMBALANCE")
    assert "76%" in msg


def test_balanced_enough_is_not_flagged(cancer):  # 63/37 split
    assert "CLASS_IMBALANCE" not in warning_codes(profile_dataset(cancer, "target"))


def test_redundant_columns():
    rng = np.random.default_rng(3)
    levels = ["HS-grad", "Bachelors", "Masters", "Doctorate"]
    edu = rng.choice(levels, 1500)
    df = pd.DataFrame({
        "education": edu,
        "education_num": [levels.index(e) + 9 for e in edu],   # same info, encoded
        "income_k": (inc := rng.normal(50, 10, 1500)),
        "income": inc * 1000,                                   # same info, rescaled (>1000 values: found by correlation)
        "noise": rng.normal(size=1500),
        "y": rng.integers(0, 2, 1500),
    })
    prof = profile_dataset(df, "y")
    redundant = {w["column"]: w["message"] for w in prof["warnings"]
                 if w["code"] == "REDUNDANT_COLUMNS"}
    assert "one-to-one" in redundant["education_num"]
    assert "correlation" in redundant["income"]
    assert "noise" not in redundant and len(redundant) == 2


def test_impossible_values():
    rng = np.random.default_rng(4)
    n = 2000
    length = rng.uniform(3.7, 10.7, n)
    length[:8] = 0                                 # diamonds-style impossible zeros
    df = pd.DataFrame({
        "length": length,
        "capital_gain": np.where(rng.random(n) < 0.9, 0, rng.integers(100, 9999, n)),  # zero-heavy: fine
        "visits": rng.integers(0, 5, n),            # zeros common: fine
        "temperature": rng.normal(-5, 10, n),       # genuinely signed: fine
        "price": rng.uniform(300, 900, n),
    })
    df.loc[:3, "price"] = -1                        # a few negative prices
    prof = profile_dataset(df, "price")
    flagged = {w["column"] for w in prof["warnings"] if w["code"] == "IMPOSSIBLE_VALUES"}
    assert flagged == {"length"}                    # the target is not a feature check
    df2 = df.rename(columns={"price": "cost"}).assign(y=rng.integers(0, 2, n))
    flagged2 = {w["column"] for w in profile_dataset(df2, "y")["warnings"]
                if w["code"] == "IMPOSSIBLE_VALUES"}
    assert flagged2 == {"length", "cost"}
