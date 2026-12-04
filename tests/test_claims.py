"""Report claim checks, on the real summary from the first adult run (2026-12-03)."""

from dsagent.tools.checks import lift_over_baselines
from dsagent.tools.claims import check_report

METRICS = {
    "metric": "roc_auc", "higher_is_better": True, "cv_folds": 5,
    "models": {"dummy": {"mean": 0.5, "std": 0.0},
               "linear": {"mean": 0.905098084843786, "std": 0.0036856153242574375},
               "lightgbm": {"mean": 0.9284299698788223, "std": 0.0027976530311266228}},
    "best_model": "lightgbm", "n_rows_used": 48790,
}
PROFILE = {
    "n_rows": 48842, "n_cols": 15, "target": "class",
    "target_info": {"task_type": "binary", "missing": 0,
                    "class_counts": {"<=50K": 37155, ">50K": 11687}, "imbalance_ratio": 3.18},
    "warnings": [
        {"code": "DUPLICATE_ROWS", "severity": "warning", "column": None,
         "message": "52 duplicate rows (0.1%); can inflate CV scores"},
        {"code": "CLASS_IMBALANCE", "severity": "warning", "column": "class",
         "message": "majority/minority = 3.2: always guessing the majority class already "
                    "scores 76% accuracy"},
    ],
}
EXTRA = {"lift": lift_over_baselines(METRICS)}

# Excerpt of the summary gpt-oss-120b wrote on the real run.
ADULT_SUMMARY = """\
| Dummy (most-frequent) | **0.500 ± 0.000** |
| Linear (Logistic Regression) | **0.905 ± 0.004** |
| LightGBM (gradient-boosted) | **0.928 ± 0.003** |
The target class is strongly imbalanced (≈ 3.2 : 1).
* LightGBM improves ROC-AUC by **0.428** over the dummy baseline.
* It also adds **0.023** over the linear baseline, a modest but statistically meaningful gain
  given the low CV-to-CV variability (SD ≈ 0.003).
* **Rows used:** 48,790 after de-duplication.
* No warnings were raised by the pipeline, but the imbalance is the primary risk.
"""


def codes(text):
    return {f.code for f in check_report(text, METRICS, PROFILE, EXTRA)}


def test_real_adult_summary_flags_exactly_the_two_known_problems():
    assert codes(ADULT_SUMMARY) == {"SIGNIFICANCE_CLAIM", "CONTRADICTS_PROFILE"}


def test_invented_number_is_flagged():
    findings = check_report("LightGBM scored 0.991 and beat logistic regression (0.905).",
                            METRICS, PROFILE, EXTRA)
    assert [f.code for f in findings] == ["UNSUPPORTED_NUMBER"]
    assert "0.991" in findings[0].message and "0.905" not in findings[0].message


def test_percentages_rounding_and_derived_numbers_are_accepted():
    text = ("LightGBM reaches 92.8% ROC-AUC, a 2.6% relative gain over the linear model "
            "(+2.3 points), on 48,842 rows; 0.1% of rows were duplicates and 76% accuracy "
            "is the trivial floor. Mean ROC-AUC 0.93.")
    assert codes(text) == set()


def test_integers_and_honest_statements_pass():
    assert codes("We used 5-fold CV over 13 features. Three warnings were found and handled; "
                 "no issues remain open.") == set()


def test_significance_allowed_when_a_test_was_run():
    metrics = {**METRICS, "significance": {"test": "paired t-test", "p": 0.01}}
    findings = check_report("The gain is statistically significant (p = 0.01).", metrics,
                            PROFILE, EXTRA)
    assert findings == []
