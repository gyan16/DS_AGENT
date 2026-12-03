"""Run one agent job end to end and keep a replayable record of it (task 8).

runs/<run_id>/
    run.json          inputs, data hash, seed, models + LLM usage, sandbox image, plan,
                      approvals, attempts, metrics, status   <- the audit record
    profile.json      full dataset profile
    code/attempt_N.py every script the agent executed, in order
    code/final.py     the script that produced the metrics (if any)
    metrics.json      results written by final.py inside the sandbox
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

from dsagent.graph import AgentState, Sandbox, build_graph
from dsagent.llm import LLMClient
from dsagent.tools.checks import lift_over_baselines

SEED = 42  # the sandbox contract tells the generated code to use this everywhere
HOST_PACKAGES = ["dsagent", "langgraph", "litellm", "pandas", "numpy", "scikit-learn",
                 "lightgbm", "docker"]

# Called with the interrupt payload ({"kind": "plan_approval", "plan": ..., ...});
# returns {"approved": bool, "feedback": str}.
Approver = Callable[[dict[str, Any]], dict[str, Any]]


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
                max_code_retries: int = 3, run_id: str | None = None) -> RunOutcome:
    """Run the agent and write runs/<run_id>/. With an approver, pause for plan approval."""
    data_path = Path(data_path).resolve()
    run_id = run_id or new_run_id()
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True)
    started = datetime.now(UTC)

    conn = sqlite3.connect(run_dir / "checkpoint.sqlite", check_same_thread=False)
    try:
        graph = build_graph(llm, sandbox, max_code_retries=max_code_retries,
                            checkpointer=SqliteSaver(conn), require_approval=approver is not None)
        config = {"configurable": {"thread_id": run_id}}
        result = graph.invoke({"goal": goal, "data_path": str(data_path), "target": target},
                              config)
        while result.get("__interrupt__"):  # paused for a human decision
            decision = approver(result["__interrupt__"][0].value)
            result = graph.invoke(Command(resume=decision), config)
        state: AgentState = graph.get_state(config).values
    finally:
        conn.close()

    write_record(run_dir, run_id=run_id, state=state, llm=llm, sandbox=sandbox,
                 data_path=data_path, started=started)
    return RunOutcome(run_id, run_dir, state)


def write_record(run_dir: Path, *, run_id: str, state: AgentState, llm: LLMClient,
                 sandbox: Sandbox, data_path: Path, started: datetime) -> None:
    code_dir = run_dir / "code"
    code_dir.mkdir(exist_ok=True)
    history = state.get("history", [])
    for h in history:
        (code_dir / f"attempt_{h['attempt']}.py").write_text(h["code"])
    final_ok = history and history[-1]["ok"]
    if final_ok:
        (code_dir / "final.py").write_text(history[-1]["code"])
        src = Path(state["last_result"]["output_dir"]) / "metrics.json"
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
        "host_versions": _versions(),
        "plan": state.get("plan"),
        "approvals": state.get("approvals", []),
        "attempts": [{k: v for k, v in h.items() if k != "code"} for h in history],
        "final_code": "code/final.py" if final_ok else None,
        "metrics": state.get("metrics"),
        "lift_over_baselines": lift_over_baselines(state["metrics"])
        if state.get("metrics") else None,
        "checks": state.get("checks", []),
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=1, default=str))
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
    if record.get("checks"):
        lines += ["## Automatic check warnings", ""]
        lines += [f"- **{c['code']}**: {c['message']}" for c in record["checks"]]
        lines.append("")
    if state.get("summary"):
        lines += ["## Summary", "", state["summary"], ""]
    warnings = state.get("profile", {}).get("warnings", [])
    if warnings:
        lines += ["## Data warnings", ""]
        lines += [f"- **{w['code']}** ({w['column']}): {w['message']}" for w in warnings]
        lines.append("")
    if record.get("error"):
        lines += ["## Error", "", "```", record["error"][-2000:], "```", ""]
    llm = record["llm"]
    lines += ["## Run facts", "",
              f"- Code attempts: {len(record['attempts'])}",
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
