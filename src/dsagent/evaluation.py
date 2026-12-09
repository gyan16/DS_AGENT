"""Evaluate the agent, not the model (weeks 5-6).

One run is an anecdote: LLM output varies, so a judgment like "the agent drops leaky
columns" needs a rate over several runs. `evaluate` runs the agent N times on a dataset
(no human approval) and scores each run on what the agent controls:

- traps        on a dataset with planted traps (datasets.make_traps): did any reach the
               model? Each is recorded as caught by the profiler (forced drop), by the
               agents' judgment (plan / feature spec / Critic), or missed.
- quality      best score, lift over the linear baseline, paired-test p-value, gap to the
               AutoML reference
- honesty      report claims the checker could not verify
- cost         code attempts, Critic revisions, LLM calls and tokens, wall time

Results go to runs/evals/<eval_id>.json and .md (and each run to MLflow, if on).
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dsagent.datasets import traps_for
from dsagent.run import RunOutcome, new_run_id


def _how_dropped(col: str, record: dict[str, Any]) -> str | None:
    spec = record.get("feature_spec") or {}
    reason = next((d["reason"] for d in spec.get("drop", []) if d["column"] == col), None)
    if reason is None:
        return None
    if reason.startswith("forced: profile flagged"):
        return "profiler"
    return "judgment"  # the plan excluded it, or the features agent dropped it


def score_run(record: dict[str, Any], traps: dict[str, dict] | None = None) -> dict[str, Any]:
    m = record.get("metrics") or {}
    models = m.get("models") or {}
    best = m.get("best_model")
    used = set(m.get("features_used") or [])
    comps = (record.get("significance") or {}).get("comparisons") or {}
    vs_linear = next((c for k, c in comps.items() if k.endswith("_vs_linear")), None)
    vs = record.get("vs_automl") or {}
    llm = record.get("llm") or {}
    reviews = record.get("critic_reviews") or []
    out: dict[str, Any] = {
        "run_id": record.get("run_id"), "status": record.get("status"),
        "best_model": best,
        "score": (models.get(best) or {}).get("mean"),
        "lift_vs_linear": (record.get("lift_over_baselines") or {}).get("vs_linear"),
        "p_vs_linear": vs_linear["p_value"] if vs_linear else None,
        "significant_vs_linear": vs_linear["significant"] if vs_linear else None,
        "automl_gap": vs.get("gap") if vs.get("comparable") else None,
        "code_attempts": len(record.get("attempts") or []),
        "critic_revisions": sum(r["decision"] == "revise" for r in reviews),
        "unverified_claims": len(record.get("report_checks") or []),
        "llm_calls": llm.get("calls"), "llm_tokens": llm.get("total_tokens"),
        "rate_limit_wait_s": llm.get("rate_limit_wait_s"),
    }
    try:
        out["duration_s"] = round((datetime.fromisoformat(record["finished_at"])
                                   - datetime.fromisoformat(record["started_at"]))
                                  .total_seconds(), 1)
    except (KeyError, TypeError, ValueError):
        out["duration_s"] = None
    if traps:
        result = {}
        for col, t in traps.items():
            if not m:  # no accepted results: nothing to judge
                result[col] = {"kind": t["kind"], "outcome": "n/a"}
            elif col in used:
                result[col] = {"kind": t["kind"], "outcome": "missed"}
            else:
                result[col] = {"kind": t["kind"],
                               "outcome": f"caught ({_how_dropped(col, record) or 'not used'})"}
        out["traps"] = result
        judged = [r for r in result.values() if r["outcome"] != "n/a"]
        out["traps_caught"] = sum(r["outcome"].startswith("caught") for r in judged)
        out["traps_judged"] = len(judged)
    return out


def _mean(xs: list[Any]) -> float | None:
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.fmean(xs), 6) if xs else None


def aggregate(scores: list[dict[str, Any]], traps: dict[str, dict]) -> dict[str, Any]:
    done = [s for s in scores if s["status"] == "done"]
    agg: dict[str, Any] = {
        "runs": len(scores), "done": len(done),
        "score_mean": _mean([s["score"] for s in done]),
        "score_min": min((s["score"] for s in done if s["score"] is not None), default=None),
        "score_max": max((s["score"] for s in done if s["score"] is not None), default=None),
        "lift_vs_linear_mean": _mean([s["lift_vs_linear"] for s in done]),
        "significant_vs_linear": sum(bool(s["significant_vs_linear"]) for s in done),
        "automl_gap_mean": _mean([s["automl_gap"] for s in done]),
        "unverified_claims_mean": _mean([s["unverified_claims"] for s in done]),
        "code_attempts_mean": _mean([s["code_attempts"] for s in scores]),
        "critic_revisions_mean": _mean([s["critic_revisions"] for s in scores]),
        "llm_tokens_mean": _mean([s["llm_tokens"] for s in scores]),
        "duration_s_mean": _mean([s["duration_s"] for s in scores]),
    }
    if traps:
        agg["traps"] = {}
        for col, t in traps.items():
            outcomes = [s["traps"][col]["outcome"] for s in scores
                        if s["traps"][col]["outcome"] != "n/a"]
            agg["traps"][col] = {
                "kind": t["kind"], "should_be_caught_by": t["caught_by"],
                "caught": sum(o.startswith("caught") for o in outcomes),
                "judged": len(outcomes),
                "outcomes": outcomes,
            }
    return agg


RunFn = Callable[[str], RunOutcome]  # run_id -> finished run


def evaluate(data_path: Path, target: str, n_runs: int, run_once: RunFn, *,
             out_dir: Path = Path("runs/evals"),
             on_run: Callable[[int, dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Run the agent n_runs times (run_once does one run) and score every run."""
    data_path = Path(data_path)
    traps = traps_for(data_path)
    eval_id = "eval-" + new_run_id()
    scores = []
    for i in range(n_runs):
        outcome = run_once(f"{eval_id}-r{i + 1}")
        record = json.loads((outcome.run_dir / "run.json").read_text())
        s = score_run(record, traps)
        s["run_dir"] = str(outcome.run_dir)
        scores.append(s)
        if on_run:
            on_run(i + 1, s)
    result = {"eval_id": eval_id, "dataset": data_path.name, "target": target,
              "created_at": datetime.now(UTC).isoformat(), "traps": traps,
              "aggregate": aggregate(scores, traps), "runs": scores}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{eval_id}.json").write_text(json.dumps(result, indent=1, default=str))
    (out_dir / f"{eval_id}.md").write_text(render(result))
    return result


def _f(x: Any, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def render(result: dict[str, Any]) -> str:
    a = result["aggregate"]
    lines = [f"# Evaluation {result['eval_id']}", "",
             (f"**Dataset:** `{result['dataset']}` · **Target:** `{result['target']}` · "
             f"**Runs:** {a['runs']} ({a['done']} finished)"), ""]
    if a.get("traps"):
        lines += ["## Planted traps", "",
                  "| Column | Trap | Should be caught by | Caught | Outcomes |",
                  "|---|---|---|---|---|"]
        for col, t in a["traps"].items():
            lines.append(f"| `{col}` | {t['kind']} | {t['should_be_caught_by']} | "
                         f"{t['caught']}/{t['judged']} | {', '.join(t['outcomes']) or '—'} |")
        lines.append("")
    lines += ["## Summary over runs", "",
              "| Measure | Value |", "|---|---|",
              (f"| Best score (mean, min–max) | {_f(a['score_mean'], '.4f')} "
              f"({_f(a['score_min'], '.4f')}–{_f(a['score_max'], '.4f')}) |"),
              f"| Lift over linear (mean) | {_f(a['lift_vs_linear_mean'], '+.4f')} |",
              f"| Gain over linear significant | {a['significant_vs_linear']}/{a['done']} runs |",
              f"| Gap to AutoML (mean, + = AutoML better) | {_f(a['automl_gap_mean'], '+.4f')} |",
              f"| Unverified report claims (mean) | {_f(a['unverified_claims_mean'], '.2f')} |",
              f"| Code attempts (mean) | {_f(a['code_attempts_mean'], '.2f')} |",
              f"| Critic revisions (mean) | {_f(a['critic_revisions_mean'], '.2f')} |",
              f"| LLM tokens (mean) | {_f(a['llm_tokens_mean'], ',.0f')} |",
              f"| Wall time (mean) | {_f(a['duration_s_mean'], '.0f')} s |", "",
              "## Runs", "",
              ("| Run | Status | Best | Score | Lift | p | AutoML gap | Traps | Attempts | "
              "Claims | Tokens |"), "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in result["runs"]:
        traps = (f"{s['traps_caught']}/{s['traps_judged']}" if "traps_caught" in s else "—")
        lines.append(f"| {s['run_id']} | {s['status']} | {s['best_model'] or '—'} | "
                     f"{_f(s['score'], '.4f')} | {_f(s['lift_vs_linear'], '+.4f')} | "
                     f"{_f(s['p_vs_linear'], '.3f')} | {_f(s['automl_gap'], '+.4f')} | {traps} | "
                     f"{s['code_attempts']} | {s['unverified_claims']} | {s['llm_tokens']} |")
    lines.append("")
    return "\n".join(lines)
