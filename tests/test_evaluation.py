"""Planted traps and the evaluation harness (weeks 5-6)."""

import json

import numpy as np
import pandas as pd
import pytest

from dsagent import datasets as ds
from dsagent.evaluation import evaluate, score_run
from dsagent.run import execute_run
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
from tests.test_graph import CRITIC_OK, FEATURES, FIXED_CODE, PLAN, SUMMARY, ScriptedLLM


@pytest.fixture
def traps_csv(tmp_path):
    """A small stand-in for adult (same target), turned into <base>-traps."""
    rng = np.random.default_rng(0)
    n = 2000
    age = rng.integers(18, 80, n)
    hours = rng.integers(10, 70, n)
    rich = (age / 80 + hours / 70 + rng.normal(0, 0.3, n)) > 1.3
    df = pd.DataFrame({"age": age, "hours-per-week": hours,
                       "class": np.where(rich, ">50K", "<=50K")})
    df = pd.concat([df, df.iloc[:20]])  # 20 duplicate rows
    base = ds.csv_path("adult", tmp_path)
    base.parent.mkdir(parents=True)
    df.to_csv(base, index=False)
    return ds.make_traps("adult", data_dir=tmp_path)


def test_traps_are_built_and_the_profiler_catches_its_three(traps_csv):
    df = pd.read_csv(traps_csv)
    assert set(ds.TRAPS) <= set(df.columns) and len(df) == 2020
    assert set(ds.traps_for(traps_csv)) == set(ds.TRAPS)
    prof = profile_dataset(df, "class")
    flagged = {(w["code"], w["column"]) for w in prof["warnings"]}
    assert {("ID_LIKE", "customer_id"), ("LEAKAGE_SUSPECT", "audit_flag"),
            ("CONSTANT", "survey_batch")} <= flagged
    assert not any(c == "bonus_paid_next_year" for _, c in flagged)  # needs judgment
    # the 20 copies are found although customer_id makes every row unique
    assert ("DUPLICATE_ROWS", None) in flagged


def _record(features_used, drops):
    return {"run_id": "r", "status": "done",
            "metrics": {**VALID_METRICS, "features_used": features_used},
            "feature_spec": {"drop": drops}, "lift_over_baselines": {"vs_linear": 0.01},
            "llm": {"calls": 5, "total_tokens": 100}, "attempts": [{}], "critic_reviews": [],
            "started_at": "2026-12-09T10:00:00+00:00", "finished_at": "2026-12-09T10:01:00+00:00"}


def test_score_run_says_who_caught_each_trap():
    traps = {c: {"kind": t.kind, "caught_by": t.caught_by} for c, t in ds.TRAPS.items()}
    rec = _record(["age", "bonus_paid_next_year"], [
        {"column": "customer_id", "reason": "forced: profile flagged ID_LIKE (ID-like column)"},
        {"column": "audit_flag", "reason": "forced: excluded by the approved plan"},
        {"column": "survey_batch", "reason": "forced: profile flagged CONSTANT (constant)"}])
    s = score_run(rec, traps)
    assert s["traps"]["customer_id"]["outcome"] == "caught (profiler)"
    assert s["traps"]["audit_flag"]["outcome"] == "caught (judgment)"
    assert s["traps"]["bonus_paid_next_year"]["outcome"] == "missed"
    assert (s["traps_caught"], s["traps_judged"]) == (3, 4) and s["duration_s"] == 60.0
    failed = score_run({**rec, "status": "failed", "metrics": None}, traps)
    assert failed["traps_judged"] == 0


def test_evaluate_runs_and_aggregates(traps_csv, tmp_path):
    clean = ["age", "hours-per-week"]
    outputs = [{**VALID_METRICS, "features_used": clean},
               {**VALID_METRICS, "features_used": clean + ["bonus_paid_next_year"]}]

    def run_once(run_id):
        i = int(run_id.rsplit("r", 1)[1])
        return execute_run(data_path=traps_csv, target="class", goal="g", run_id=run_id,
                           llm=ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY]),
                           sandbox=MetricsSandbox(tmp_path / f"s{i}", [outputs[i - 1]]),
                           runs_dir=tmp_path / "runs")

    for i in (1, 2):
        (tmp_path / f"s{i}").mkdir()
    seen = []
    result = evaluate(traps_csv, "class", 2, run_once, out_dir=tmp_path / "evals",
                      on_run=lambda i, s: seen.append(i))
    a = result["aggregate"]
    assert seen == [1, 2] and a["runs"] == 2 and a["done"] == 2
    bonus = a["traps"]["bonus_paid_next_year"]
    assert (bonus["caught"], bonus["judged"]) == (1, 2)
    assert a["traps"]["customer_id"]["caught"] == 2
    md = (tmp_path / "evals" / f"{result['eval_id']}.md").read_text()
    assert "| `bonus_paid_next_year` | post_outcome_leak | judgment | 1/2 |" in md
    saved = json.loads((tmp_path / "evals" / f"{result['eval_id']}.json").read_text())
    assert len(saved["runs"]) == 2
