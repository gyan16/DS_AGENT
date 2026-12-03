"""Single-agent loop as a LangGraph state graph (weeks 1-2).

    profile -> plan -> write_code -> execute --ok--> summarize -> END
                           ^            |
                           +--error-----+  (up to max_code_retries, then -> failed)

Any node that hits the LLM budget sets status="budget_exceeded" and the graph stops.
In weeks 3-4 these nodes become separate agents (Profiling, Modeling, Critic, Report)
under a supervisor; the state and checkpointing stay the same.
"""

from __future__ import annotations

import json
import operator
import re
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from dsagent import prompts
from dsagent.llm import BudgetExceeded, LLMClient
from dsagent.sandbox.runner import SandboxResult
from dsagent.tools.profiling import profile_dataset

Status = Literal["running", "done", "failed", "budget_exceeded"]


class Sandbox(Protocol):
    def run(self, code: str, data_dir: Path | None = None,
            timeout_s: int | None = None) -> SandboxResult: ...


class AgentState(TypedDict, total=False):
    # inputs
    goal: str
    data_path: str          # CSV on the host
    target: str
    # working state
    profile: dict[str, Any]
    plan: dict[str, Any]
    code: str
    attempts: int
    last_result: dict[str, Any]
    metrics: dict[str, Any]
    summary: str
    status: Status
    error: str
    # audit trail: one entry per executed script (appended, never overwritten)
    history: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------- helpers

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_JSON_BLOCK = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    return (m.group(1) if m else text).strip()


def extract_json(text: str) -> dict[str, Any]:
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else text
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model reply")
    return json.loads(raw[start : end + 1])


def compact_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """What the LLM needs from the profile, without per-column noise."""
    return {
        "n_rows": profile["n_rows"],
        "n_cols": profile["n_cols"],
        "target_info": profile["target_info"],
        "columns": {c: {k: p[k] for k in ("kind", "missing_pct", "n_unique")}
                    for c, p in profile["columns"].items()},
        "warnings": profile["warnings"],
    }


def _text(response: Any) -> str:
    return response.choices[0].message.content or ""


# ---------------------------------------------------------------- graph

def build_graph(llm: LLMClient, sandbox: Sandbox, *, max_code_retries: int = 3,
                checkpointer: Any = None):
    max_attempts = max_code_retries + 1

    def guarded(node):
        """Turn a budget overrun inside a node into a clean stop."""
        def wrapper(state: AgentState) -> dict[str, Any]:
            try:
                return node(state)
            except BudgetExceeded as exc:
                return {"status": "budget_exceeded", "error": str(exc)}
        wrapper.__name__ = node.__name__
        return wrapper

    def profile(state: AgentState) -> dict[str, Any]:
        df = pd.read_csv(state["data_path"])
        return {"profile": profile_dataset(df, state["target"]), "attempts": 0,
                "status": "running"}

    def plan(state: AgentState) -> dict[str, Any]:
        reply = llm.complete([
            {"role": "system", "content": prompts.PLAN_SYSTEM},
            {"role": "user", "content": prompts.PLAN_USER.format(
                goal=state["goal"], target=state["target"],
                profile=json.dumps(compact_profile(state["profile"]), indent=1))},
        ], role="planner")
        try:
            parsed = extract_json(_text(reply))
        except (ValueError, json.JSONDecodeError):
            parsed = {"raw_plan": _text(reply)}  # still usable as text by the coder
        return {"plan": parsed}

    def write_code(state: AgentState) -> dict[str, Any]:
        dataset_file = Path(state["data_path"]).name
        system = prompts.CODE_SYSTEM.format(dataset_file=dataset_file)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompts.CODE_USER.format(
                plan=json.dumps(state["plan"], indent=1), target=state["target"],
                warnings=json.dumps(state["profile"]["warnings"], indent=1))},
        ]
        last = state.get("last_result")
        if last and not last["ok"]:  # retry: show the failed script and its traceback
            messages.append({"role": "user", "content": prompts.FIX_USER.format(
                attempt=state["attempts"], max_attempts=max_attempts,
                code=state["code"], result=last["for_llm"])})
        reply = llm.complete(messages, role="coder")
        return {"code": extract_code(_text(reply))}

    def execute(state: AgentState) -> dict[str, Any]:
        res = sandbox.run(state["code"], data_dir=Path(state["data_path"]).parent)
        metrics, problem = None, None
        if res.ok:
            path = res.output_dir / "metrics.json"
            try:
                metrics = json.loads(path.read_text())
            except FileNotFoundError:
                problem = "Script finished but did not write /output/metrics.json"
            except json.JSONDecodeError as exc:
                problem = f"/output/metrics.json is not valid JSON: {exc}"
        ok = res.ok and problem is None
        for_llm = res.for_llm() + (f"\nPROBLEM: {problem}" if problem else "")
        attempt = state["attempts"] + 1
        record = {
            "attempt": attempt, "ok": ok, "exit_code": res.exit_code,
            "timed_out": res.timed_out, "oom_killed": res.oom_killed,
            "duration_s": round(res.duration_s, 2), "code": state["code"],
            "stderr_tail": res.stderr[-2000:], "artifacts": res.artifacts,
        }
        update: dict[str, Any] = {
            "attempts": attempt, "history": [record],
            "last_result": {"ok": ok, "for_llm": for_llm, "output_dir": str(res.output_dir)},
        }
        if metrics is not None:
            update["metrics"] = metrics
        return update

    def summarize(state: AgentState) -> dict[str, Any]:
        reply = llm.complete([
            {"role": "system", "content": prompts.SUMMARY_SYSTEM},
            {"role": "user", "content": prompts.SUMMARY_USER.format(
                goal=state["goal"], plan=json.dumps(state["plan"]),
                metrics=json.dumps(state["metrics"], indent=1),
                warnings=json.dumps([w["code"] + ":" + str(w["column"])
                                     for w in state["profile"]["warnings"]]))},
        ], role="reporter")
        return {"summary": _text(reply), "status": "done"}

    def failed(state: AgentState) -> dict[str, Any]:
        return {"status": "failed",
                "error": f"Code still failing after {state['attempts']} attempts; "
                         "escalating to a human. Last result:\n"
                         + state["last_result"]["for_llm"][-3000:]}

    # --- routing
    def stop_if_over_budget(next_node: str):
        def route(state: AgentState) -> str:
            return END if state.get("status") == "budget_exceeded" else next_node
        return route

    def after_execute(state: AgentState) -> str:
        if state["last_result"]["ok"]:
            return "summarize"
        return "write_code" if state["attempts"] < max_attempts else "failed"

    g = StateGraph(AgentState)
    for node in (profile, plan, write_code, execute, summarize, failed):
        g.add_node(node.__name__, guarded(node))
    g.add_edge(START, "profile")
    g.add_edge("profile", "plan")
    g.add_conditional_edges("plan", stop_if_over_budget("write_code"), ["write_code", END])
    g.add_conditional_edges("write_code", stop_if_over_budget("execute"), ["execute", END])
    g.add_conditional_edges("execute", after_execute, ["summarize", "write_code", "failed"])
    g.add_edge("summarize", END)
    g.add_edge("failed", END)
    return g.compile(checkpointer=checkpointer)
