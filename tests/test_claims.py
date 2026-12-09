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


def test_significance_claims_follow_the_paired_test():
    sig_yes = {"test": "t", "alpha": 0.05, "comparisons": {
        "lightgbm_vs_linear": {"mean_diff": 0.023, "p_value": 0.0012, "significant": True}}}
    sig_no = {"test": "t", "alpha": 0.05, "comparisons": {
        "lightgbm_vs_linear": {"mean_diff": 0.023, "p_value": 0.21, "significant": False}}}
    claim = "The gain over the linear model is statistically significant (p = 0.0012)."
    assert check_report(claim, METRICS, PROFILE, EXTRA, significance=sig_yes) == []
    found = check_report("The gain is statistically significant.", METRICS, PROFILE, EXTRA,
                         significance=sig_no)
    assert [f.code for f in found] == ["SIGNIFICANCE_CLAIM"] and "p=0.21" in found[0].message
    # saying the test did NOT show a difference is honest, with or without a test
    honest = "The gain is not statistically significant with 5 folds (p = 0.21)."
    assert check_report(honest, METRICS, PROFILE, EXTRA, significance=sig_no) == []
    assert codes("The difference was not significant.") == set()
    # beating the dummy is significant, but that does not license the headline claim
    sig_mixed = {"comparisons": {
        "lightgbm_vs_linear": {"p_value": 0.21, "significant": False},
        "lightgbm_vs_dummy": {"p_value": 0.0001, "significant": True}}}
    assert [f.code for f in check_report("LightGBM is significantly better.", METRICS, PROFILE,
                                         EXTRA, significance=sig_mixed)] == ["SIGNIFICANCE_CLAIM"]


def test_dedup_contradiction_from_the_second_adult_run():
    from dsagent.tools.claims import handling_facts

    profile = {**PROFILE, "warnings": PROFILE["warnings"] + [
        {"code": "REDUNDANT_COLUMNS", "severity": "info", "column": "education-num",
         "message": "same information as 'education'"}]}
    spec = {"drop": [{"column": "education-num", "reason": "forced: excluded by the plan"}]}
    metrics = {**METRICS, "features_used": ["age", "education"]}
    facts = handling_facts(profile, metrics, spec)
    assert facts["DUPLICATE_ROWS"] == "52 rows removed before modeling (48842 -> 48790)"
    assert "not used" in facts["REDUNDANT_COLUMNS(education-num)"]

    # what the reporter wrote on 2026-12-04, although the code ran df.drop_duplicates()
    text = ("| **Duplicate rows (≈ 0.1 %)** | No explicit de-duplication was applied in this run. |\n"
            "* Performance optimism - because duplicates were not removed, AUCs may be high.")
    found = check_report(text, metrics, profile, EXTRA, facts)
    assert [f.code for f in found] == ["CONTRADICTS_FACTS"]
    assert check_report("52 duplicate rows were removed.", metrics, profile, EXTRA, facts) == []
