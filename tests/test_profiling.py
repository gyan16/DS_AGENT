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
