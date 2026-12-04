"""Features agent: turns the approved plan into a feature specification.

The LLM proposes the spec; `normalize_spec` then enforces what must hold whatever the model
said, so a weak or confused model cannot reintroduce a column the profile or the plan ruled
out. Every forced change is recorded in the spec's "enforced" list for the audit trail.
"""

from __future__ import annotations

import re
from typing import Any

# Profile warnings that always remove a column.
FORCED_DROP_CODES = {"ID_LIKE": "ID-like column", "LEAKAGE_SUSPECT": "suspected target leakage",
                     "CONSTANT": "constant column"}


def normalize_spec(raw: dict[str, Any] | None, profile: dict[str, Any],
                   plan: dict[str, Any] | None) -> dict[str, Any]:
    columns = [c for c in profile["columns"] if c != profile["target"]]
    raw = raw if isinstance(raw, dict) else {}
    enforced: list[str] = []

    forced: dict[str, str] = {}
    for w in profile.get("warnings", []):
        if w["code"] in FORCED_DROP_CODES and w.get("column") in columns:
            forced[w["column"]] = f"forced: profile flagged {w['code']} ({FORCED_DROP_CODES[w['code']]})"
    for c in (plan or {}).get("exclude_columns") or []:
        if c in columns:
            forced.setdefault(c, "forced: excluded by the approved plan")

    drop: dict[str, str] = {}
    for d in raw.get("drop") or []:
        col = d.get("column") if isinstance(d, dict) else d
        if col in columns:
            drop[col] = (d.get("reason") if isinstance(d, dict) else None) or "dropped by spec"
        elif col == profile["target"]:
            continue
        elif col is not None:
            enforced.append(f"ignored drop of unknown column {col!r}")
    for col, reason in forced.items():
        if col not in drop:
            enforced.append(f"dropped {col!r}: {reason.removeprefix('forced: ')}")
        drop[col] = reason

    proposed = raw.get("use_columns")
    if isinstance(proposed, list) and proposed:
        use = []
        for c in proposed:
            if c == profile["target"]:
                enforced.append("removed the target from use_columns")
            elif c not in columns:
                enforced.append(f"ignored unknown column {c!r} in use_columns")
            elif c not in drop and c not in use:
                use.append(c)
        # every column ends up somewhere
        for c in columns:
            if c not in use and c not in drop:
                drop[c] = "not listed in use_columns"
    else:
        if raw:
            enforced.append("no use_columns given: using every column that is not dropped")
        use = [c for c in columns if c not in drop]

    derived = [d for d in raw.get("derived") or [] if isinstance(d, dict) and d.get("name")]
    target = profile["target"]
    kept_derived = []
    for d in derived:
        if re.search(rf"(?<![\w]){re.escape(target)}(?![\w])", str(d.get("formula", ""))):
            enforced.append(f"removed derived feature {d['name']!r}: its formula uses the target")
        else:
            kept_derived.append(d)
    transforms = [t for t in raw.get("transforms") or []
                  if isinstance(t, dict) and t.get("column") in use]

    return {
        "use_columns": use,
        "drop": [{"column": c, "reason": r} for c, r in drop.items()],
        "transforms": transforms,
        "derived": kept_derived,
        "encoding": raw.get("encoding") or {},
        "notes": raw.get("notes", ""),
        "enforced": enforced,
    }
