"""Is the best model's gain real? A paired test on the per-fold CV scores (weeks 5-6).

Until weeks 5-6 the report was told never to claim significance, because no test was run
(the first adult report called a 0.023 gain "statistically meaningful"). Now the generated
code reports the score of every model on every fold (the folds are the same for all models,
which the contract requires), and this module tests the difference in code, not in the LLM.

The test is the corrected resampled t-test (Nadeau & Bengio, 2003). A plain paired t-test
on CV folds is too optimistic: the training sets of different folds overlap, so the fold
differences are not independent. The correction inflates the variance by
(1/k + n_test/n_train), where n_test/n_train = 1/(k-1) for k-fold CV. With 5 folds the test
has little power: "not significant" means "not shown", not "no difference".
"""

from __future__ import annotations

import math
from typing import Any

from scipy import stats

ALPHA = 0.05
TEST_NAME = "corrected resampled t-test (Nadeau & Bengio 2003), two-sided, on CV fold scores"


def _folds(model: dict[str, Any]) -> list[float] | None:
    fs = model.get("fold_scores") if isinstance(model, dict) else None
    if not isinstance(fs, list) or len(fs) < 2:
        return None
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in fs):
        return None
    return [float(x) for x in fs]


def corrected_paired_t(a: list[float], b: list[float]) -> dict[str, Any]:
    """Test mean(a - b) != 0 for scores from the same k CV folds."""
    k = len(a)
    d = [x - y for x, y in zip(a, b, strict=True)]
    mean = sum(d) / k
    var = sum((x - mean) ** 2 for x in d) / (k - 1)
    corrected = (1 / k + 1 / (k - 1)) * var
    if corrected == 0:  # identical differences on every fold
        t, p = (math.inf, 0.0) if mean != 0 else (0.0, 1.0)
    else:
        t = mean / math.sqrt(corrected)
        p = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"mean_diff": round(mean, 6), "t": round(t, 3) if math.isfinite(t) else t,
            "p_value": round(p, 4), "folds": k}


def significance(metrics: dict[str, Any]) -> dict[str, Any] | None:
    """Best model vs each baseline, if every model involved reports its fold scores.

    mean_diff is in the metric's own units with "positive = best model is better".
    """
    models, best, hib = (metrics.get("models") or {}), metrics.get("best_model"), \
        metrics.get("higher_is_better")
    if best not in models or not isinstance(hib, bool):
        return None
    best_folds = _folds(models[best])
    if best_folds is None:
        return None
    sign = 1 if hib else -1
    out: dict[str, Any] = {}
    for other in ("linear", "dummy"):
        if other == best or other not in models:
            continue
        other_folds = _folds(models[other])
        if other_folds is None or len(other_folds) != len(best_folds):
            continue
        r = corrected_paired_t([sign * x for x in best_folds], [sign * x for x in other_folds])
        r["significant"] = r["p_value"] < ALPHA and r["mean_diff"] > 0
        out[f"{best}_vs_{other}"] = r
    if not out:
        return None
    return {"test": TEST_NAME, "alpha": ALPHA, "comparisons": out}
