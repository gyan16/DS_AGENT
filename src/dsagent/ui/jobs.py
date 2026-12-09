"""Agent runs in background threads, with plan approval answered from the UI (weeks 7-8).

A run takes minutes and may pause for a human decision. The UI page re-renders every few
seconds, so the run lives in a thread here, not in the page:

- `Job.events` collects one entry per agent step (from execute_run's on_event), so the page
  can show progress.
- When the graph pauses for plan approval, the run's approver puts the question on
  `Job.question` and blocks until the page calls `Job.answer(...)`. Nothing is approved
  by default: an unanswered run waits (and the run record says who decided what).
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from dsagent.run import RunOutcome, new_run_id

# what each agent step means, for the progress list
STEP_LABELS = {
    "supervisor": "Supervisor routed the work",
    "profiling": "Profiled the data",
    "planner": "Planner wrote a plan",
    "approve_plan": "Plan decision recorded",
    "features": "Features agent wrote the feature spec",
    "modeling_code": "Modeling agent wrote a script",
    "modeling_execute": "Script ran in the sandbox",
    "critic": "Critic reviewed the results",
    "report": "Report agent wrote the summary",
    "automl": "Scoring the AutoML reference",
}


def describe_event(node: str, update: dict[str, Any]) -> str | None:
    """One line for the progress list (None = not worth showing)."""
    if node == "supervisor":
        trace = (update.get("trace") or [{}])[-1]
        return f"→ {trace.get('to')}: {trace.get('reason')}" if trace else None
    label = STEP_LABELS.get(node, node)
    if node == "modeling_execute":
        h = (update.get("history") or [{}])[-1]
        verdict = "ok" if h.get("ok") else f"failed: {(h.get('problem') or 'error')[:120]}"
        return f"{label} (attempt {h.get('attempt')}): {verdict}"
    if node == "critic":
        r = (update.get("critic_reviews") or [{}])[-1]
        verified = sum(i.get("verified", False) for i in r.get("issues", []))
        return f"{label}: {r.get('decision')} ({verified} verified issue(s))"
    if update.get("status") in ("failed", "budget_exceeded", "rejected"):
        return f"{label}: {update['status']}: {str(update.get('error', ''))[:200]}"
    return label


@dataclass
class Job:
    run_id: str
    params: dict[str, Any]
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "starting"        # starting | running | waiting | finished | crashed
    question: dict[str, Any] | None = None
    outcome: RunOutcome | None = None
    error: str | None = None
    started: float = field(default_factory=time.time)
    _answers: queue.Queue = field(default_factory=queue.Queue, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)

    # --- called from the run's thread
    def on_event(self, node: str, update: dict[str, Any]) -> None:
        text = describe_event(node, update)
        if text:
            self.events.append({"t": round(time.time() - self.started, 1), "node": node,
                                "text": text})

    def approver(self, question: dict[str, Any]) -> dict[str, Any]:
        self.question, self.status = question, "waiting"
        decision = self._answers.get()  # blocks until the UI answers
        self.question, self.status = None, "running"
        return decision

    # --- called from the UI
    def answer(self, approved: bool, feedback: str = "") -> None:
        self._answers.put({"approved": approved, "feedback": feedback.strip()})

    @property
    def done(self) -> bool:
        return self.status in ("finished", "crashed")


RunFn = Callable[..., RunOutcome]  # execute_run(run_id=..., approver=..., on_event=..., **params)


class JobRegistry:
    """All jobs of this UI process (shared by every browser session)."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def start(self, run_fn: RunFn, params: dict[str, Any], *, approve: bool = True) -> Job:
        job = Job(run_id=new_run_id(), params=params)

        def target() -> None:
            job.status = "running"
            try:
                job.outcome = run_fn(run_id=job.run_id, on_event=job.on_event,
                                     approver=job.approver if approve else None, **params)
                job.status = "finished"
            except Exception as exc:  # noqa: BLE001 - shown in the UI
                job.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}"
                job.status = "crashed"

        job.thread = threading.Thread(target=target, name=f"dsagent-{job.run_id}", daemon=True)
        with self._lock:
            self.jobs[job.run_id] = job
        job.thread.start()
        return job

    def active(self) -> list[Job]:
        return [j for j in self.jobs.values() if not j.done]
