"""Critic agent: an LLM review of the code and results, with evidence that is checked.

The rule checks (tools/checks.py) already stopped anything that is exactly wrong. The LLM
Critic adds judgment: leakage hidden in preprocessing, plan steps that were skipped,
overfitting, misleading evaluation. A free-tier model reviewing code will sometimes invent
problems, so every issue must quote evidence that is found verbatim (ignoring whitespace and
case) in the script, the metrics, the plan or the feature spec. Issues without verified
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
    ev = _norm(evidence.strip().strip("`").strip())
    if len(ev) < 4:  # "x", "cv" - too short to mean anything
        return False
    return any(ev in _norm(s) for s in sources)


def assess(raw: dict[str, Any] | None, *, code: str, metrics: dict[str, Any],
           plan: dict[str, Any] | None, feature_spec: dict[str, Any] | None) -> dict[str, Any]:
    """Verify the Critic's issues and decide whether they block.

    Returns {"raw_verdict", "issues": [... with "verified"], "blocking": [...], "parse_error"}.
    """
    if not isinstance(raw, dict):
        return {"raw_verdict": None, "issues": [], "blocking": [],
                "parse_error": "the Critic's reply was not a JSON object"}
    sources = [code, json.dumps(metrics, indent=1), json.dumps(metrics),
               json.dumps(plan or {}, indent=1), json.dumps(feature_spec or {}, indent=1),
               json.dumps(plan or {}), json.dumps(feature_spec or {})]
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
