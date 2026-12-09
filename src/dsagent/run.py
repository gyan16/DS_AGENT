"""Run one agent job end to end and keep a replayable record of it (task 8).

runs/<run_id>/
    run.json          inputs, data hash, seed, models + LLM usage, sandbox image, plan,
                      approvals, feature spec, attempts, critic reviews, report claim
                      checks, supervisor routing trace, metrics, status   <- the audit record
    profile.json      full dataset profile
    code/attempt_N.py every script the agent executed, in order
    code/final.py     the script that produced the metrics (if any)
    metrics.json      results written by final.py inside the sandbox
    llm_log.jsonl     every LLM call: role, model, full messages, reply, finish reason
    report.md         human-readable summary
    checkpoint.sqlite LangGraph checkpoints (inspect / resume the run)

`replay_run` re-executes code/final.py on the same data in the sandbox and checks
that the metrics come out identical.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from dsagent.automl import compare as compare_automl
from dsagent.config import ModelRoute
from dsagent.graph import AgentState, Profiler, Sandbox, build_graph, local_profiler
from dsagent.llm import LLMClient
from dsagent.tools.checks import lift_over_baselines
from dsagent.tools.stats import significance

SEED = 42  # the sandbox contract tells the generated code to use this everywhere
HOST_PACKAGES = ["dsagent", "langgraph", "litellm", "pandas", "numpy", "scikit-learn",
                 "lightgbm", "docker"]

# Called with the interrupt payload ({"kind": "plan_approval", "plan": ..., ...});
# returns {"approved": bool, "feedback": str}.
Approver = Callable[[dict[str, Any]], dict[str, Any]]
# (data path, profile, the run's metric, data sha256) -> AutoML reference result (automl.py)
Reference = Callable[[Path, dict[str, Any], str | None, str], dict[str, Any]]


@dataclass
class RunOutcome:
    run_id: str
    run_dir: Path
    state: AgentState

    @property
    def status(self) -> str:
        return self.state.get("status", "unknown")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for pkg in HOST_PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def execute_run(*, data_path: Path, target: str, goal: str, llm: LLMClient, sandbox: Sandbox,
                runs_dir: Path = Path("runs"), approver: Approver | None = None,
                max_code_retries: int = 3, max_critic_rounds: int = 2,
                profiler: Profiler = local_profiler, routes: dict[str, ModelRoute] | None = None,
                tools: str = "local", run_id: str | None = None,
                reference: Reference | None = None,
                on_event: Callable[[str, dict[str, Any]], None] | None = None) -> RunOutcome:
    """Run the agent and write runs/<run_id>/. With an approver, pause for plan approval.

    reference: optional AutoML reference (automl.run_reference), run after the agent with the
    agent's metric; the record then holds the gap between the agent and AutoML.
    on_event: optional progress callback (node name, state update), e.g. for the UI.
    """
    data_path = Path(data_path).resolve()
    run_id = run_id or new_run_id()
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True)
    started = datetime.now(UTC)

    conn = sqlite3.connect(run_dir / "checkpoint.sqlite", check_same_thread=False)
    try:
        graph = build_graph(llm, sandbox, max_code_retries=max_code_retries,
                            max_critic_rounds=max_critic_rounds, checkpointer=SqliteSaver(conn),
                            require_approval=approver is not None, profiler=profiler,
                            routes=routes)
        config = {"configurable": {"thread_id": run_id}}
        try:
            payload: Any = {"goal": goal, "data_path": str(data_path), "target": target}
            while True:
                for chunk in graph.stream(payload, config, stream_mode="updates"):
                    for node, update in chunk.items():
                        if on_event and node != "__interrupt__":
                            on_event(node, update or {})
                pending = graph.get_state(config).interrupts
                if not pending:
                    break
                payload = Command(resume=approver(pending[0].value))  # paused for a human
            state: AgentState = graph.get_state(config).values
        except Exception as exc:  # noqa: BLE001 - an unexpected crash still gets a record
            state = {**graph.get_state(config).values, "status": "failed",
                     "error": f"Run crashed: {type(exc).__name__}: {exc}"}
    finally:
        conn.close()

    automl = None
    if reference and state.get("metrics") and state.get("profile"):
        if on_event:
            on_event("automl", {})
        try:
            automl = reference(data_path, state["profile"], state["metrics"].get("metric"),
                               sha256_file(data_path))
        except Exception as exc:  # noqa: BLE001 - the reference must never lose the run
            automl = {"error": f"{type(exc).__name__}: {exc}"}
    write_record(run_dir, run_id=run_id, state=state, llm=llm, sandbox=sandbox,
                 data_path=data_path, started=started, tools=tools, automl=automl)
    return RunOutcome(run_id, run_dir, state)


def write_record(run_dir: Path, *, run_id: str, state: AgentState, llm: LLMClient,
                 sandbox: Sandbox, data_path: Path, started: datetime,
                 tools: str = "local", automl: dict[str, Any] | None = None) -> None:
    code_dir = run_dir / "code"
    code_dir.mkdir(exist_ok=True)
    history = state.get("history", [])
    for h in history:
        (code_dir / f"attempt_{h['attempt']}.py").write_text(h["code"])
    # final.py = the script whose results were accepted (the last attempt can be a failed
    # Critic-requested revision, in which case the earlier accepted script stands)
    final_ok = bool(state.get("final_code"))
    if final_ok:
        (code_dir / "final.py").write_text(state["final_code"])
        src = Path(state["final_output_dir"]) / "metrics.json"
        if src.exists():
            shutil.copy(src, run_dir / "metrics.json")

    if "profile" in state:
        (run_dir / "profile.json").write_text(json.dumps(state["profile"], indent=1))

    describe = getattr(sandbox, "describe", None)
    record = {
        "run_id": run_id,
        "status": state.get("status"),
        "error": state.get("error"),
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "inputs": {"goal": state.get("goal"), "target": state.get("target"),
                   "data_path": str(data_path)},
        "data": {"sha256": sha256_file(data_path), "bytes": data_path.stat().st_size,
                 "n_rows": state.get("profile", {}).get("n_rows")},
        "seed": SEED,
        "llm": {"route": llm.route.chain, **llm.usage.summary(),
                "calls_detail": [asdict(c) for c in llm.usage.calls]},
        "sandbox": describe() if describe else {"type": type(sandbox).__name__},
        "tools": tools,
        "host_versions": _versions(),
        "plan": state.get("plan"),
        "approvals": state.get("approvals", []),
        "feature_spec": state.get("feature_spec"),
        "attempts": [{k: v for k, v in h.items() if k != "code"} for h in history],
        "final_code": "code/final.py" if final_ok else None,
        "final_attempt": state.get("final_attempt"),
        "critic_reviews": state.get("critic_reviews", []),
        "revision_failed": bool(state.get("revision_failed")),
        "report_checks": state.get("report_checks", []),
        "routing": state.get("trace", []),
        "metrics": state.get("metrics"),
        "lift_over_baselines": lift_over_baselines(state["metrics"])
        if state.get("metrics") else None,
        "significance": significance(state["metrics"]) if state.get("metrics") else None,
        "automl": automl,
        "vs_automl": compare_automl(state.get("metrics"), automl),
        "checks": state.get("checks", []),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=1, default=str))
    # every prompt and reply, one JSON object per line (what the agent was told and said)
    with open(run_dir / "llm_log.jsonl", "w") as f:
        f.writelines(json.dumps(entry, default=str) + "\n" for entry in llm.usage.transcript)
    (run_dir / "report.md").write_text(render_report(record, state))


def render_report(record: dict[str, Any], state: AgentState) -> str:
    lines = [f"# Run {record['run_id']}", "",
             f"**Goal:** {record['inputs']['goal']}  ",
             f"**Target:** `{record['inputs']['target']}`  ",
             f"**Status:** {record['status']}  ",
             (f"**Data:** `{Path(record['inputs']['data_path']).name}` "
              f"(sha256 `{record['data']['sha256'][:12]}…`, {record['data']['n_rows']} rows)"),
             ""]
    m = record.get("metrics")
    if m and isinstance(m.get("models"), dict):
        lines += [f"## Results ({m.get('metric')}, {m.get('cv_folds', '?')}-fold CV)", "",
                  "| Model | Mean | Std |", "|---|---|---|"]
        for name, s in m["models"].items():
            star = " ⭐" if name == m.get("best_model") else ""
            lines.append(f"| {name}{star} | {s.get('mean', float('nan')):.4f} "
                         f"| {s.get('std', float('nan')):.4f} |")
        lines.append("")
        lift = record.get("lift_over_baselines")
        if lift:
            lines += ["**Best model vs baselines:** " + ", ".join(
                f"{k.removeprefix('vs_')} {v:+.4f}" for k, v in lift.items()), ""]
    sig = record.get("significance")
    if sig:
        lines += ["## Is the gain real?", "", f"_{sig['test']}, alpha {sig['alpha']}._", "",
                  "| Comparison | Mean gain | p-value | Significant |", "|---|---|---|---|"]
        for name, c in sig["comparisons"].items():
            lines.append(f"| {name.replace('_vs_', ' vs ')} | {c['mean_diff']:+.4f} "
                         f"| {c['p_value']:.4f} | {'yes' if c['significant'] else 'no'} |")
        lines.append("")
    vs = record.get("vs_automl")
    auto = record.get("automl")
    if vs and vs.get("comparable"):
        verdict = ("within AutoML's fold-to-fold noise" if vs["within_automl_noise"]
                   else "AutoML is better" if vs["gap"] > 0 else "the agent is better")
        lines += ["## Agent vs AutoML reference", "",
                  f"| | {vs['metric']} |", "|---|---|",
                  f"| Agent ({vs['agent_best']}) | {vs['agent_score']:.4f} |",
                  (f"| AutoGluon ({auto['config']['presets']}, {auto['config']['time_limit']}s "
                  f"per fold) | {vs['automl_score']:.4f} ± {vs['automl_std']:.4f} |"), "",
                  f"Gap {vs['gap']:+.4f} (positive = AutoML better): {verdict}.", ""]
    elif auto and auto.get("error"):
        lines += ["## Agent vs AutoML reference", "",
                  "The AutoML reference could not be computed:", "", "```",
                  auto["error"][-800:], "```", ""]
    elif vs:
        lines += ["## Agent vs AutoML reference", "", f"Not comparable: {vs['reason']}.", ""]
    fi = (m or {}).get("feature_importance")
    if isinstance(fi, dict) and fi:
        top = sorted(((k, v) for k, v in fi.items() if isinstance(v, (int, float))),
                     key=lambda kv: -abs(kv[1]))[:10]
        total = sum(abs(v) for _, v in top) or 1.0
        lines += [f"## What drives the predictions ({m.get('best_model')})", "",
                  "| Feature | Share of importance |", "|---|---|"]
        lines += [f"| `{k}` | {abs(v) / total:.1%} |" for k, v in top]
        lines.append("")
    if record.get("checks"):
        lines += ["## Automatic check warnings", ""]
        lines += [f"- **{c['code']}**: {c['message']}" for c in record["checks"]]
        lines.append("")
    if state.get("summary"):
        lines += ["## Summary", "", state["summary"], ""]
    if record.get("report_checks"):
        lines += ["## Claims the checker could not verify", "",
                  ("_The summary above was written by an LLM; these statements in it are not "
                   "supported by the metrics or profile._"), ""]
        lines += [f"- **{c['code']}**: {c['message']}" for c in record["report_checks"]]
        lines.append("")
    reviews = record.get("critic_reviews") or []
    if reviews:
        lines += ["## Critic", ""]
        for r in reviews:
            verified = [i for i in r["issues"] if i["verified"]]
            lines.append(f"- Round {r['round']} (attempt {r['attempt']}): **{r['decision']}**, "
                         f"{len(verified)} verified issue(s), "
                         f"{len(r['issues']) - len(verified)} discarded for missing evidence"
                         + (f"; reply unreadable: {r['parse_error']}" if r.get("parse_error")
                            else ""))
            for i in verified:
                lines.append(f"  - [{i['severity']}/{i['category']}] {i['problem']}")
        if record.get("revision_failed"):
            lines.append("- The last requested revision failed to run; the results above are "
                         "from the previously reviewed script, and its issues remain open.")
        lines.append("")
    spec = record.get("feature_spec")
    if spec:
        lines += ["## Features", "", f"- Used ({len(spec['use_columns'])}): "
                  + ", ".join(f"`{c}`" for c in spec["use_columns"])]
        lines += [f"- Dropped `{d['column']}`: {d['reason']}" for d in spec["drop"]]
        lines += [f"- Derived `{d['name']}` = {d.get('formula', '?')}" for d in spec["derived"]]
        lines += [f"- Enforced: {e}" for e in spec.get("enforced", [])]
        lines.append("")
    warnings = state.get("profile", {}).get("warnings", [])
    if warnings:
        lines += ["## Data warnings", ""]
        lines += [f"- **{w['code']}** ({w['column']}): {w['message']}" for w in warnings]
        lines.append("")
    if record.get("error"):
        lines += ["## Error", "", "```", record["error"][-2000:], "```", ""]
    llm = record["llm"]
    lines += ["## Run facts", "",
              f"- Code attempts: {len(record['attempts'])}"
              + (f" (accepted: attempt {record['final_attempt']})" if record.get("final_attempt")
                 else ""),
              "- Agent route: " + " → ".join(t["to"] for t in record.get("routing", [])),
              f"- LLM calls: {llm['calls']} ({llm['total_tokens']} tokens) via {llm['calls_by_model']}",
              f"- Seed: {record['seed']}",
              f"- Final code: `{record['final_code']}`" if record["final_code"] else "- No successful code",
              ""]
    return "\n".join(lines)


def replay_run(run_dir: Path, sandbox: Sandbox, data_path: Path | None = None,
               tol: float = 1e-9) -> dict[str, Any]:
    """Re-run code/final.py on the same data; report whether data and metrics match."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "run.json").read_text())
    if not record.get("final_code"):
        raise ValueError(f"Run {record['run_id']} has no successful code to replay")
    data_path = Path(data_path or record["inputs"]["data_path"])
    data_matches = sha256_file(data_path) == record["data"]["sha256"]

    res = sandbox.run((run_dir / "code" / "final.py").read_text(), data_dir=data_path.parent)
    replayed = None
    if res.ok and (res.output_dir / "metrics.json").exists():
        replayed = json.loads((res.output_dir / "metrics.json").read_text())
    original = record["metrics"]

    def same(a: dict | None, b: dict | None) -> bool:
        if not a or not b or set(a.get("models", {})) != set(b.get("models", {})):
            return False
        return all(abs(a["models"][k]["mean"] - b["models"][k]["mean"]) <= tol
                   for k in a["models"])

    return {"run_id": record["run_id"], "data_matches": data_matches,
            "execution_ok": res.ok, "metrics_match": same(original, replayed),
            "original": original, "replayed": replayed,
            "stderr_tail": res.stderr[-1000:] if not res.ok else ""}
