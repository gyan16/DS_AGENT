"""Multi-agent graph (weeks 3-4): a supervisor routes work between specialised agents.

                         +-----------------------------------------+
                         |               supervisor                | (deterministic routing,
                         +-----------------------------------------+  agents/supervisor.py)
          |          |            |            |              |            |
      profiling   planner   approve_plan   features   modeling_code    critic   report
       (tools)    (LLM)       (human)       (LLM)     -> execute         (LLM +   (LLM +
                                                      -> fix, retry     evidence  claim
                                                         <= N           checks)   checks)

- Every agent returns to the supervisor, which picks the next one from the state alone and
  logs why (state["trace"]). The modeling agent's write -> run -> fix loop is internal.
- The Critic can send work back to modeling up to `max_critic_rounds` times; issues only
  block when their quoted evidence is found in the code / metrics / plan / spec.
- approve_plan is a human checkpoint (LangGraph `interrupt`): the run pauses until the caller
  resumes it with Command(resume={"approved": bool, "feedback": str}).
- Any agent that hits the LLM budget sets status="budget_exceeded" and the run stops.
"""

from __future__ import annotations

import json
import operator
import re
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from dsagent import prompts
from dsagent.agents import critic as critic_agent
from dsagent.agents.features import normalize_spec
from dsagent.agents.supervisor import decide
from dsagent.config import ModelRoute
from dsagent.llm import AllModelsFailed, BudgetExceeded, LLMClient
from dsagent.sandbox.runner import SandboxResult
from dsagent.tools.checks import (
    Finding,
    as_dicts,
    check_code,
    check_metrics,
    findings_text,
    lift_over_baselines,
)
from dsagent.tools.claims import check_report, handling_facts
from dsagent.tools.profiling import profile_dataset
from dsagent.tools.stats import significance

Status = Literal["running", "done", "failed", "budget_exceeded", "rejected"]
MAX_PLAN_REVISIONS = 3
RECURSION_LIMIT = 200
AGENTS = ("profiling", "planner", "approve_plan", "features", "modeling_code", "critic", "report")


class Sandbox(Protocol):
    def run(self, code: str, data_dir: Path | None = None,
            timeout_s: int | None = None) -> SandboxResult: ...


Profiler = Callable[[str, str], dict[str, Any]]  # (csv path, target) -> profile


def local_profiler(data_path: str, target: str) -> dict[str, Any]:
    return profile_dataset(pd.read_csv(data_path), target)


class AgentState(TypedDict, total=False):
    # inputs
    goal: str
    data_path: str          # CSV on the host
    target: str
    # routing
    next: str
    trace: Annotated[list[dict[str, Any]], operator.add]   # every supervisor decision
    # profiling / planning
    profile: dict[str, Any]
    plan: dict[str, Any]
    plan_feedback: str      # reviewer feedback on the last rejected plan
    plan_revisions: int
    plan_approved: bool
    approvals: Annotated[list[dict[str, Any]], operator.add]  # audit: every human decision
    # features
    feature_spec: dict[str, Any]
    # modeling
    needs_modeling: bool
    code: str
    attempts: int           # scripts executed in the whole run (numbers history entries)
    round_attempts: int     # scripts executed in the current modeling round
    last_result: dict[str, Any]
    metrics: dict[str, Any]
    checks: list[dict[str, str]]  # rule-check warnings on the accepted metrics
    final_attempt: int      # attempt that produced `metrics`
    final_code: str
    final_output_dir: str
    revision_failed: bool   # a Critic-requested revision never ran; earlier results kept
    # critic
    critic_round: int
    critic_feedback: str
    reviewed_attempt: int
    critic_reviews: Annotated[list[dict[str, Any]], operator.add]
    # report
    summary: str
    report_checks: list[dict[str, str]]
    status: Status
    error: str
    # audit trail: one entry per executed script (appended, never overwritten)
    history: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------- helpers

_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_JSON_BLOCK = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL)


_OPEN_FENCE = re.compile(r"^\s*```[\w+-]*[ \t]*\n?")
_CLOSE_FENCE = re.compile(r"\n?```\s*$")


def extract_code(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1).strip()
    # an unclosed (or truncated) fence: drop the fence lines instead of executing them
    # (credit-g run of 2026-12-04: attempt 1 failed with SyntaxError on "```python")
    return _CLOSE_FENCE.sub("", _OPEN_FENCE.sub("", text)).strip()


def extract_json(text: str) -> dict[str, Any]:
    m = _JSON_BLOCK.search(text)
    raw = m.group(1) if m else text
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in model reply")
    return json.loads(raw[start : end + 1])


def _try_json(text: str) -> dict[str, Any] | None:
    try:
        return extract_json(text)
    except (ValueError, json.JSONDecodeError):
        return None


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


def profile_facts(profile: dict[str, Any]) -> dict[str, Any]:
    return {"n_rows": profile["n_rows"], "n_cols": profile["n_cols"],
            "target_info": profile["target_info"]}


def _text(response: Any) -> str:
    return response.choices[0].message.content or ""


# ---------------------------------------------------------------- graph

def build_graph(llm: LLMClient, sandbox: Sandbox, *, max_code_retries: int = 3,
                max_critic_rounds: int = 2, checkpointer: Any = None,
                require_approval: bool = False, profiler: Profiler = local_profiler,
                routes: dict[str, ModelRoute] | None = None):
    """Compile the agent graph.

    require_approval: pause after planning for a human decision (needs a checkpointer,
    because the paused run must be saved). The CLI turns it on; benchmarks leave it off.
    max_critic_rounds: how many times the Critic may send work back to modeling.
    profiler / sandbox: local tools or MCP-backed ones (dsagent.mcp.client).
    routes: optional per-role model routes (config `roles:`).
    """
    if require_approval and checkpointer is None:
        raise ValueError("require_approval=True needs a checkpointer to save the paused run")
    max_attempts = max_code_retries + 1
    routes = routes or {}

    def ask(messages: list[dict[str, Any]], role: str) -> str:
        return _text(llm.complete(messages, role=role, route=routes.get(role)))

    def guarded(node):
        """Turn a budget overrun or an LLM outage inside a node into a clean stop."""
        def wrapper(state: AgentState) -> dict[str, Any]:
            try:
                return node(state)
            except BudgetExceeded as exc:
                return {"status": "budget_exceeded", "error": str(exc)}
            except AllModelsFailed as exc:
                return {"status": "failed",
                        "error": f"No LLM could answer in {node.__name__}: {exc}"}
        wrapper.__name__ = node.__name__
        return wrapper

    # ------------------------------------------------------------ supervisor
    def supervisor(state: AgentState) -> dict[str, Any]:
        nxt, reason = decide(state, require_approval=require_approval)
        return {"next": nxt, "trace": [{"to": "END" if nxt == END else nxt, "reason": reason}]}

    # ------------------------------------------------------------ profiling agent
    def profiling(state: AgentState) -> dict[str, Any]:
        return {"profile": profiler(state["data_path"], state["target"]), "attempts": 0,
                "critic_round": 0, "status": "running"}

    def planner(state: AgentState) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": prompts.PLAN_SYSTEM},
            {"role": "user", "content": prompts.PLAN_USER.format(
                goal=state["goal"], target=state["target"],
                profile=json.dumps(compact_profile(state["profile"]), indent=1))},
        ]
        if state.get("plan_feedback"):  # revising a rejected plan
            messages.append({"role": "user", "content": prompts.PLAN_REVISE.format(
                previous_plan=json.dumps(state["plan"], indent=1),
                feedback=state["plan_feedback"])})
        reply = ask(messages, "planner")
        parsed = _try_json(reply) or {"raw_plan": reply}  # still usable as text by the coder
        return {"plan": parsed, "plan_revisions": state.get("plan_revisions", -1) + 1,
                "plan_feedback": "", "plan_approved": False}

    def approve_plan(state: AgentState) -> dict[str, Any]:
        decision = interrupt({
            "kind": "plan_approval",
            "plan": state["plan"],
            "revision": state["plan_revisions"],
            "warnings": [f"{w['severity']}: {w['code']} ({w['column']})"
                         for w in state["profile"]["warnings"]],
        })
        if isinstance(decision, bool):
            decision = {"approved": decision}
        approved = bool(decision.get("approved"))
        feedback = (decision.get("feedback") or "").strip()
        update: dict[str, Any] = {"approvals": [{
            "kind": "plan", "revision": state["plan_revisions"],
            "approved": approved, "feedback": feedback}]}
        if approved:
            update["plan_approved"] = True
        elif feedback and state["plan_revisions"] < MAX_PLAN_REVISIONS:
            update["plan_feedback"] = feedback
        else:
            update["status"] = "rejected"
            update["error"] = ("Plan rejected by reviewer" if not feedback
                               else f"Plan rejected after {MAX_PLAN_REVISIONS} revisions")
        return update

    # ------------------------------------------------------------ features agent
    def features(state: AgentState) -> dict[str, Any]:
        reply = ask([
            {"role": "system", "content": prompts.FEATURES_SYSTEM},
            {"role": "user", "content": prompts.FEATURES_USER.format(
                plan=json.dumps(state["plan"], indent=1), target=state["target"],
                profile=json.dumps(compact_profile(state["profile"]), indent=1))},
        ], "features")
        raw = _try_json(reply)
        spec = normalize_spec(raw, state["profile"], state["plan"])
        if raw is None:
            spec["enforced"].insert(0, "the spec reply was not JSON: default spec used")
        return {"feature_spec": spec, "needs_modeling": True, "round_attempts": 0}

    # ------------------------------------------------------------ modeling agent
    def modeling_code(state: AgentState) -> dict[str, Any]:
        dataset_file = Path(state["data_path"]).name
        messages = [
            {"role": "system", "content": prompts.CODE_SYSTEM.format(dataset_file=dataset_file)},
            {"role": "user", "content": prompts.CODE_USER.format(
                plan=json.dumps(state["plan"], indent=1),
                feature_spec=json.dumps(
                    {k: v for k, v in state["feature_spec"].items() if k != "enforced"},
                    indent=1),
                target=state["target"],
                warnings=json.dumps(state["profile"]["warnings"], indent=1))},
        ]
        last = state.get("last_result")
        if state.get("round_attempts", 0) > 0 and last and not last["ok"]:
            # fixing a crash: show the failed script and its traceback
            messages.append({"role": "user", "content": prompts.FIX_USER.format(
                attempt=state["round_attempts"], max_attempts=max_attempts,
                code=state["code"], result=last["for_llm"])})
        elif state.get("critic_feedback"):
            # revising after the Critic sent the work back
            messages.append({"role": "user", "content": prompts.CRITIC_REVISE_USER.format(
                round=state.get("critic_round", 0), code=state.get("final_code", ""),
                issues=state["critic_feedback"])})
        return {"code": extract_code(ask(messages, "coder"))}

    def modeling_execute(state: AgentState) -> dict[str, Any]:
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
        findings: list[Finding] = []
        if metrics is not None:  # the code ran: now check WHAT it produced
            findings = (check_code(state["code"], state["profile"])
                        + check_metrics(metrics, state["profile"], state.get("plan"),
                                        state.get("feature_spec")))
            errors = [f for f in findings if f.severity == "error"]
            if errors:
                problem = ("The script ran, but its results failed the automatic checks:\n"
                           + findings_text(errors))
        ok = res.ok and problem is None
        for_llm = res.for_llm() + (f"\nPROBLEM: {problem}" if problem else "")
        attempt = state.get("attempts", 0) + 1
        round_attempts = state.get("round_attempts", 0) + 1
        record = {
            "attempt": attempt, "round": state.get("critic_round", 0) + 1, "ok": ok,
            "exit_code": res.exit_code, "timed_out": res.timed_out, "oom_killed": res.oom_killed,
            "duration_s": round(res.duration_s, 2), "code": state["code"],
            "stdout_tail": res.stdout[-4000:], "stderr_tail": res.stderr[-2000:],
            "artifacts": res.artifacts,
            "checks": as_dicts(findings), "problem": problem,
        }
        update: dict[str, Any] = {
            "attempts": attempt, "round_attempts": round_attempts, "history": [record],
            "last_result": {"ok": ok, "for_llm": for_llm, "output_dir": str(res.output_dir)},
        }
        if ok:  # only results that passed the checks become the run's metrics
            update.update(metrics=metrics, checks=as_dicts(findings), final_attempt=attempt,
                          final_code=state["code"], final_output_dir=str(res.output_dir),
                          needs_modeling=False, critic_feedback="", revision_failed=False)
        elif round_attempts >= max_attempts:
            if state.get("metrics"):  # a Critic revision failed: keep the reviewed results
                update.update(needs_modeling=False, revision_failed=True)
            else:
                update.update(status="failed", error=(
                    f"Code still failing after {round_attempts} attempts; "
                    "escalating to a human. Last result:\n" + for_llm[-3000:]))
        return update

    # ------------------------------------------------------------ critic agent
    def critic(state: AgentState) -> dict[str, Any]:
        rnd = state.get("critic_round", 0) + 1
        metrics = {**state["metrics"], "lift_over_baselines": lift_over_baselines(state["metrics"]),
                   "significance": significance(state["metrics"])}
        warnings_text = json.dumps([f"{w['code']} ({w['column']}): {w['message']}"
                                    for w in state["profile"]["warnings"]], indent=1)
        rule_text = findings_text([Finding(**c) for c in state.get("checks", [])]) or "none"
        reply = ask([
            {"role": "system", "content": prompts.CRITIC_SYSTEM},
            {"role": "user", "content": prompts.CRITIC_USER.format(
                plan=json.dumps(state["plan"], indent=1),
                feature_spec=json.dumps(state["feature_spec"], indent=1),
                warnings=warnings_text, rule_warnings=rule_text,
                metrics=json.dumps(metrics, indent=1), code=state["final_code"],
                round=rnd, max_rounds=max_critic_rounds + 1)},
        ], "critic")
        result = critic_agent.assess(_try_json(reply), code=state["final_code"], metrics=metrics,
                                     plan=state.get("plan"), feature_spec=state.get("feature_spec"),
                                     context=[warnings_text, rule_text])
        revisions_done = rnd - 1
        revise = bool(result["blocking"]) and revisions_done < max_critic_rounds
        review = {
            "round": rnd, "attempt": state["final_attempt"],
            "decision": "revise" if revise else "accept",
            "raw_verdict": result["raw_verdict"], "parse_error": result["parse_error"],
            "issues": result["issues"],
            "unresolved": [] if revise else result["blocking"],
        }
        update: dict[str, Any] = {"critic_round": rnd, "reviewed_attempt": state["final_attempt"],
                                  "critic_reviews": [review]}
        if revise:
            update.update(needs_modeling=True, round_attempts=0,
                          critic_feedback=critic_agent.feedback_text(result["blocking"]))
        return update

    # ------------------------------------------------------------ report agent
    def report(state: AgentState) -> dict[str, Any]:
        metrics = state["metrics"]
        lift = lift_over_baselines(metrics)
        sig = significance(metrics)  # computed here, never by the LLM
        reviews = state.get("critic_reviews", [])
        last_review = reviews[-1] if reviews else {}
        unresolved = last_review.get("unresolved", [])
        if state.get("revision_failed"):  # the Critic's requested fixes never ran
            unresolved = [i for i in last_review.get("issues", [])
                          if i["verified"] and i["severity"] in critic_agent.BLOCKING]
        critic_summary = {
            "reviews": len(reviews),
            "revisions_requested": sum(r["decision"] == "revise" for r in reviews),
            "unresolved_issues": [{k: i[k] for k in ("severity", "category", "problem")}
                                  for i in unresolved],
            "last_revision_failed": bool(state.get("revision_failed")),
        }
        messages = [
            {"role": "system", "content": prompts.SUMMARY_SYSTEM},
            {"role": "user", "content": prompts.SUMMARY_USER.format(
                goal=state["goal"], plan=json.dumps(state["plan"]),
                feature_spec=json.dumps(state["feature_spec"]),
                metrics=json.dumps({**metrics, "lift_over_baselines": lift,
                                    "significance": sig,
                                    "check_warnings": state.get("checks", [])}, indent=1),
                facts=json.dumps({**profile_facts(state["profile"]),
                                  "how_warnings_were_handled": handling_facts(
                                      state["profile"], metrics, state["feature_spec"])}),
                warnings=json.dumps([w["code"] + ":" + str(w["column"])
                                     for w in state["profile"]["warnings"]]),
                critic=json.dumps(critic_summary))},
        ]
        summary = ask(messages, "reporter")
        extra = {"lift": lift}
        facts = handling_facts(state["profile"], metrics, state["feature_spec"])
        findings = check_report(summary, metrics, state["profile"], extra, facts, sig)
        if findings:  # one rewrite with the exact problems; whatever remains is shown
            messages += [{"role": "assistant", "content": summary},
                         {"role": "user", "content": prompts.SUMMARY_REVISE.format(
                             findings=findings_text(findings))}]
            try:
                summary = ask(messages, "reporter")
                findings = check_report(summary, metrics, state["profile"], extra, facts, sig)
            except BudgetExceeded:
                pass  # keep the first summary; its findings are reported below it
        return {"summary": summary, "report_checks": as_dicts(findings), "status": "done"}

    # ------------------------------------------------------------ wiring
    def after_code(state: AgentState) -> str:
        return "supervisor" if state.get("status") == "budget_exceeded" else "modeling_execute"

    def after_execute(state: AgentState) -> str:
        last = state["last_result"]
        if not last["ok"] and state["round_attempts"] < max_attempts:
            return "modeling_code"
        return "supervisor"

    def route(state: AgentState) -> str:
        return state["next"]

    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor)
    agents = {"profiling": profiling, "planner": planner, "features": features,
              "modeling_code": modeling_code, "critic": critic, "report": report}
    if require_approval:
        agents["approve_plan"] = approve_plan
    for name, node in agents.items():
        g.add_node(name, guarded(node))
    g.add_node("modeling_execute", modeling_execute)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, [*agents, END])
    for name in agents:
        if name != "modeling_code":
            g.add_edge(name, "supervisor")
    g.add_conditional_edges("modeling_code", after_code, ["modeling_execute", "supervisor"])
    g.add_conditional_edges("modeling_execute", after_execute, ["modeling_code", "supervisor"])
    # The hub-and-spoke shape takes ~2 steps per agent turn; LangGraph's default limit (25)
    # is too low once retries and Critic rounds add up. Budgets stop runaway runs instead.
    return g.compile(checkpointer=checkpointer).with_config(recursion_limit=RECURSION_LIMIT)
