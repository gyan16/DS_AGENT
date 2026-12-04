"""Critic agent: an LLM review of the code and results, with evidence that is checked.

The rule checks (tools/checks.py) already stopped anything that is exactly wrong. The LLM
Critic adds judgment: leakage hidden in preprocessing, plan steps that were skipped,
overfitting, misleading evaluation. A free-tier model reviewing code will sometimes invent
problems, so every issue must quote evidence that is found verbatim (ignoring whitespace and
case) in the script, the metrics, the plan, the feature spec or the warnings it was shown. Issues without verified
evidence are kept in the record as "unverified" but can never send work back.
"""

from __future__ import annotations

import json
import re
from typing import Any

BLOCKING = ("blocker", "major")
SEVERITIES = ("blocker", "major", "minor")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def evidence_found(evidence: str, sources: list[str]) -> bool:
    """True if the quote appears in one source. A quote shortened with "..." counts when
    every piece appears in that source, in order."""
    pieces = [_norm(p.strip().strip("`").strip())
              for p in re.split(r"\.\.\.|…", evidence)]
    pieces = [p for p in pieces if p]
    if not pieces or sum(len(p) for p in pieces) < 4:  # "x", "cv": too short to mean anything
        return False
    for source in map(_norm, sources):
        pos = 0
        for p in pieces:
            pos = source.find(p, pos)
            if pos == -1:
                break
            pos += len(p)
        else:
            return True
    return False


def assess(raw: dict[str, Any] | None, *, code: str, metrics: dict[str, Any],
           plan: dict[str, Any] | None, feature_spec: dict[str, Any] | None,
           context: list[str] | None = None) -> dict[str, Any]:
    """Verify the Critic's issues and decide whether they block.

    `context`: other texts the Critic was shown and may quote (profile warnings, rule-check
    warnings). An issue about a step the code is *missing* can't quote the code, so it
    quotes the warning that calls for the step instead.

    Returns {"raw_verdict", "issues": [... with "verified"], "blocking": [...], "parse_error"}.
    """
    if not isinstance(raw, dict):
        return {"raw_verdict": None, "issues": [], "blocking": [],
                "parse_error": "the Critic's reply was not a JSON object"}
    sources = [code, json.dumps(metrics, indent=1), json.dumps(metrics),
               json.dumps(plan or {}, indent=1), json.dumps(feature_spec or {}, indent=1),
               json.dumps(plan or {}), json.dumps(feature_spec or {}), *(context or [])]
    issues = []
    for item in raw.get("issues") or []:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "minor")).lower()
        severity = severity if severity in SEVERITIES else "minor"
        evidence = str(item.get("evidence") or "")
        verified = evidence_found(evidence, sources)
        issues.append({
            "severity": severity,
            "category": str(item.get("category") or "other"),
            "problem": str(item.get("problem") or ""),
            "evidence": evidence,
            "fix": str(item.get("fix") or ""),
            "verified": verified,
        })
    blocking = [i for i in issues if i["verified"] and i["severity"] in BLOCKING]
    return {"raw_verdict": raw.get("verdict"), "issues": issues, "blocking": blocking,
            "parse_error": None}


def feedback_text(blocking: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{n}. [{i['severity']}/{i['category']}] {i['problem']}\n"
        f"   evidence: {i['evidence']}\n   fix: {i['fix']}"
        for n, i in enumerate(blocking, 1))
