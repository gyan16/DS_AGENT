"""Supervisor: decides which agent works next, from the shared state alone.

Routing is deterministic on purpose (decision 15): the order of work is a fixed protocol,
and the interesting judgment lives in the agents and the Critic. An LLM supervisor would add
a call per step and a way to skip the Critic; this one can't. Every decision and its reason
is appended to the run's routing trace.

    profiling -> planner -> [approve_plan] -> features -> modeling -> critic --accept--> report
                    ^            |                           ^          |
                    +--feedback--+                           +-revise---+ (<= max_critic_rounds)
"""

from __future__ import annotations

from typing import Any

TERMINAL = ("done", "failed", "budget_exceeded", "rejected")
END = "__end__"


def decide(state: dict[str, Any], *, require_approval: bool) -> tuple[str, str]:
    status = state.get("status")
    if status in TERMINAL:
        return END, f"run is {status}"
    if "profile" not in state:
        return "profiling", "no profile yet"
    if state.get("plan_feedback"):
        return "planner", "reviewer asked for a revised plan"
    if "plan" not in state:
        return "planner", "no plan yet"
    if require_approval and not state.get("plan_approved"):
        return "approve_plan", "plan needs human approval"
    if "feature_spec" not in state:
        return "features", "plan approved; no feature spec yet"
    if state.get("needs_modeling"):
        if state.get("critic_feedback") and state.get("round_attempts", 0) == 0:
            return "modeling_code", "Critic sent the work back"
        return "modeling_code", "feature spec ready; no checked results yet"
    if state.get("metrics") and state.get("reviewed_attempt") != state.get("final_attempt"):
        return "critic", f"results of attempt {state.get('final_attempt')} not reviewed yet"
    if state.get("metrics") and "summary" not in state:
        return "report", "results reviewed"
    return END, "nothing left to do"
