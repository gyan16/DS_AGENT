"""Deterministic checks on the claims in a written report (weeks 3-4).

The adult run of 2026-12-03 showed the two ways an LLM summary goes wrong even when the
numbers behind it are right: it called a 0.023 gain "statistically meaningful" with no test,
and said "no warnings were raised" when the profiler had raised three. These checks catch
that class of problem exactly, so the Report agent can be asked to fix it:

- UNSUPPORTED_NUMBER   a decimal number or percentage that matches nothing in the metrics,
                       the lift over baselines or the profile facts (at the shown precision)
- SIGNIFICANCE_CLAIM   "statistically significant/meaningful" when no test was run, or
                       when the paired test (tools/stats.py) found no significant gain
- CONTRADICTS_PROFILE  "no (data) warnings/issues" when the profile raised warnings
- CONTRADICTS_FACTS    says duplicates were not removed when the rows used show they were
                       (the adult run of 2026-12-04 did exactly this: the reporter never sees
                       the code, so `handling_facts` now tells it what was done)
"""

from __future__ import annotations

import math
import re
from typing import Any

from dsagent.tools.checks import Finding

# 0.928, .5, 92.8%, 1,234.5 - numbers with a decimal point or a percent sign. Plain integers
# ("5-fold", "13 features") are too often counts or labels to check reliably.
_NUMBER = re.compile(r"(?<![\w.])[-+]?(\d{1,3}(?:,\d{3})+|\d+)?(\.\d+)?(\s?%)?(?!\w|\.\d)")
_SIGNIFICANCE = re.compile(
    r"statistically\s+(significant|meaningful|reliable)|\bsignificantly\s+(better|outperform|"
    r"higher|lower|improv)", re.IGNORECASE)
_P_VALUE = re.compile(r"\bp\s*[<=]\s*0?\.\d", re.IGNORECASE)
# "not statistically significant", "no significant ...": statements that the test did NOT
# show a difference are fine, so they are removed before looking for a claim.
_NEGATED_SIGNIFICANCE = re.compile(
    r"\b(not|no|isn't|wasn't|never|without)\s+(\w+\s+){0,2}(statistically\s+)?"
    r"(significant\w*|meaningful)", re.IGNORECASE)
_NO_WARNINGS = re.compile(r"\bno\s+(data\s+)?(quality\s+)?(warnings?|issues|problems)\b"
                          r"(?!\s+(remain|were\s+left|left))", re.IGNORECASE)


_NOT_DEDUPED = re.compile(
    r"no\s+(explicit\s+)?de-?\s?duplication|duplicates?\s+(rows\s+)?(were|was|are)\s+not\s+"
    r"removed|(did\s+not|didn't|without)\s+(remov\w*|drop\w*)\s+(the\s+)?duplicate|"
    r"duplicates?\s+(were\s+)?(not|never)\s+(dropped|removed|handled)", re.IGNORECASE)


def handling_facts(profile: dict[str, Any], metrics: dict[str, Any] | None,
                   feature_spec: dict[str, Any] | None) -> dict[str, str]:
    """How each profile warning was handled, computed from what the code reported."""
    metrics = metrics or {}
    used = set(metrics.get("features_used") or [])
    dropped = {d["column"]: d["reason"] for d in (feature_spec or {}).get("drop", [])}
    n_rows, n_used = profile.get("n_rows"), metrics.get("n_rows_used")
    facts: dict[str, str] = {}
    for w in profile.get("warnings", []):
        code, col = w["code"], w.get("column")
        key = f"{code}({col})" if col else code
        if code == "DUPLICATE_ROWS" and isinstance(n_used, int) and isinstance(n_rows, int):
            removed = n_rows - n_used
            facts[key] = (f"{removed} rows removed before modeling ({n_rows} -> {n_used})"
                          if removed > 0 else "no rows were removed; duplicates were kept")
        elif code == "CLASS_IMBALANCE":
            facts[key] = f"primary metric {metrics.get('metric')}, CV folds {metrics.get('cv_folds')}"
        elif col:
            if col in used:
                facts[key] = f"column {col!r} was used as a feature"
            elif col in dropped:
                facts[key] = f"column {col!r} was not used ({dropped[col]})"
            else:
                facts[key] = f"column {col!r} was not used"
    return facts


def known_numbers(metrics: dict[str, Any] | None, profile: dict[str, Any] | None = None,
                  extra: dict[str, Any] | None = None) -> list[float]:
    """Every number the report is allowed to quote (and simple ones derived from them)."""
    found: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)) and math.isfinite(x):
            found.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):  # numbers inside warning messages ("52 duplicate rows (0.1%)")
            for m in re.finditer(r"\d+(?:\.\d+)?", x):
                found.append(float(m.group()))

    walk(metrics or {})
    walk(extra or {})
    if profile:
        walk({k: profile.get(k) for k in ("n_rows", "n_cols", "target_info")})
        walk([w.get("message", "") for w in profile.get("warnings", [])])
    models = (metrics or {}).get("models") or {}
    means = [v["mean"] for v in models.values() if isinstance(v, dict)
             and isinstance(v.get("mean"), (int, float))]
    # differences between any two model scores ("+0.023 over the linear model")
    found += [abs(a - b) for i, a in enumerate(means) for b in means[i + 1:]]
    # relative improvements in percent ("2.6% better")
    found += [abs(a - b) / abs(b) * 100 for a in means for b in means if b and a != b]
    return found


def _parse(match: re.Match) -> tuple[float, float, bool] | None:
    """(value, tolerance from shown precision, is_percent) for a regex match, or None."""
    whole, frac, pct = match.group(1), match.group(2), match.group(3)
    if not frac and not pct:
        return None
    if not whole and not frac:
        return None
    text = (whole or "0").replace(",", "") + (frac or "")
    value = float(text)
    decimals = len(frac) - 1 if frac else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    return value, tol, bool(pct)


def check_report(text: str, metrics: dict[str, Any] | None, profile: dict[str, Any] | None,
                 extra: dict[str, Any] | None = None,
                 facts: dict[str, str] | None = None,
                 significance: dict[str, Any] | None = None) -> list[Finding]:
    out: list[Finding] = []
    allowed = known_numbers(metrics, profile, {**(extra or {}), "facts": facts or {},
                                               "significance": significance or {}})

    def supported(value: float, tol: float, pct: bool) -> bool:
        # 92.8% may be 0.928; "2.3 points" may be a 0.023 lift; tolerances scale with it
        scales = (0.01, 1.0) if pct else (1.0, 0.01)
        return any(abs(abs(value * k) - a) <= tol * k for k in scales for a in allowed)

    bad: list[str] = []
    for m in _NUMBER.finditer(text):
        parsed = _parse(m)
        if parsed and not supported(*parsed):
            bad.append(m.group().strip())
    if bad:
        out.append(Finding("UNSUPPORTED_NUMBER", "warning",
                           "numbers not found in the metrics or profile: "
                           + ", ".join(dict.fromkeys(bad))))

    comparisons = (significance or {}).get("comparisons") or {}
    claim = _SIGNIFICANCE.search(_NEGATED_SIGNIFICANCE.sub("", text))
    if not comparisons:  # with no test, quoting a p-value is a significance claim too
        claim = claim or _P_VALUE.search(text)
    if claim:
        if not comparisons:
            out.append(Finding("SIGNIFICANCE_CLAIM", "warning",
                               f"claims significance ({claim.group()!r}) but no statistical "
                               "test was run"))
        # the headline claim is the gain over the linear baseline; beating the dummy is
        # almost always "significant" and must not license a claim about the real gain
        headline = [c for k, c in comparisons.items() if k.endswith("_vs_linear")] \
            or list(comparisons.values())
        if comparisons and not any(c.get("significant") for c in headline):
            ps = ", ".join(f"{k} p={c['p_value']}" for k, c in comparisons.items())
            out.append(Finding("SIGNIFICANCE_CLAIM", "warning",
                               f"claims significance ({claim.group()!r}) but the paired test "
                               f"found none ({ps})"))

    warnings = (profile or {}).get("warnings") or []
    if warnings:
        m = _NO_WARNINGS.search(text)
        if m:
            codes = ", ".join(w["code"] for w in warnings)
            out.append(Finding("CONTRADICTS_PROFILE", "warning",
                               f"says {m.group()!r} but the profile raised: {codes}"))

    dup = (facts or {}).get("DUPLICATE_ROWS", "")
    if "rows removed" in dup:
        m = _NOT_DEDUPED.search(text)
        if m:
            out.append(Finding("CONTRADICTS_FACTS", "warning",
                               f"says {m.group()!r} but {dup}"))
    return out
