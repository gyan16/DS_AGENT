"""Human plan-approval checkpoint (task 6). Scripted LLM, fake sandbox: no Docker, no key."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from dsagent.graph import MAX_PLAN_REVISIONS, build_graph
from dsagent.sandbox.runner import SandboxResult
from tests.test_graph import (  # noqa: F401
    CRITIC_OK,
    FEATURES,
    FIXED_CODE,
    PLAN,
    SUMMARY,
    ScriptedLLM,
    csv_path,
    inputs,
)

PLAN_V2 = json.dumps({**json.loads(PLAN), "metric": "pr_auc"})


VALID_METRICS = {
    "metric": "roc_auc", "higher_is_better": True, "cv_folds": 5,
    "models": {"dummy": {"mean": 0.5, "std": 0.0, "fold_scores": [0.5] * 5},
               "linear": {"mean": 0.99, "std": 0.01, "train_mean": 0.995,
                          "fold_scores": [0.98, 0.99, 1.0, 0.99, 0.99]},
               "lightgbm": {"mean": 0.98, "std": 0.01, "train_mean": 1.0,
                            "fold_scores": [0.97, 0.98, 0.99, 0.98, 0.98]}},
    "best_model": "linear", "n_rows_used": 569, "features_used": ["mean radius", "mean texture"],
    "feature_importance": {"mean radius": 0.7, "mean texture": 0.3},
}


class MetricsSandbox:
    """Pretends the script ran and wrote metrics.json (one entry per call; last one repeats)."""

    def __init__(self, tmp, outputs=None):
        self.tmp, self.calls = tmp, 0
        self.outputs = outputs or [VALID_METRICS]

    def run(self, code, data_dir=None, timeout_s=None):
        self.calls += 1
        out = self.tmp / f"out{self.calls}"
        out.mkdir()
        metrics = self.outputs[min(self.calls, len(self.outputs)) - 1]
        (out / "metrics.json").write_text(json.dumps(metrics))
        return SandboxResult(exit_code=0, stdout="ok", stderr="", timed_out=False,
                             oom_killed=False, duration_s=0.1, output_dir=out)


def make(llm, tmp_path):
    sandbox = MetricsSandbox(tmp_path)
    graph = build_graph(llm, sandbox, checkpointer=InMemorySaver(), require_approval=True)
    return graph, sandbox, {"configurable": {"thread_id": "t1"}}


def test_needs_checkpointer(tmp_path):
    with pytest.raises(ValueError):
        build_graph(ScriptedLLM([]), MetricsSandbox(tmp_path), require_approval=True)


def test_pauses_for_approval_then_runs(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    graph, sandbox, cfg = make(llm, tmp_path)

    first = graph.invoke(inputs(csv_path), cfg)
    # paused before any code was written or run
    question = first["__interrupt__"][0].value
    assert question["kind"] == "plan_approval" and question["plan"]["metric"] == "roc_auc"
    assert sandbox.calls == 0 and llm.usage.summary()["calls"] == 1
    assert graph.get_state(cfg).next == ("approve_plan",)

    final = graph.invoke(Command(resume={"approved": True}), cfg)
    assert final["status"] == "done"
    assert final["approvals"] == [{"kind": "plan", "revision": 0, "approved": True, "feedback": ""}]
    assert sandbox.calls == 1


def test_feedback_revises_the_plan(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN, PLAN_V2, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
    graph, _, cfg = make(llm, tmp_path)

    graph.invoke(inputs(csv_path), cfg)
    second = graph.invoke(Command(resume={"approved": False,
                                          "feedback": "Use PR-AUC, the classes are imbalanced"}), cfg)
    # paused again, now on the revised plan
    question = second["__interrupt__"][0].value
    assert question["revision"] == 1 and question["plan"]["metric"] == "pr_auc"
    revise_prompt = llm.prompts[1][-1]["content"]
    assert "Use PR-AUC" in revise_prompt and "roc_auc" in revise_prompt  # saw old plan + feedback

    final = graph.invoke(Command(resume=True), cfg)  # a bare True also approves
    assert final["status"] == "done" and final["plan"]["metric"] == "pr_auc"
    assert [a["approved"] for a in final["approvals"]] == [False, True]


def test_reject_without_feedback_stops(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN])
    graph, sandbox, cfg = make(llm, tmp_path)
    graph.invoke(inputs(csv_path), cfg)
    final = graph.invoke(Command(resume={"approved": False}), cfg)
    assert final["status"] == "rejected" and sandbox.calls == 0


def test_revision_limit(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN] * (MAX_PLAN_REVISIONS + 1))
    graph, sandbox, cfg = make(llm, tmp_path)
    graph.invoke(inputs(csv_path), cfg)
    for _ in range(MAX_PLAN_REVISIONS + 1):
        result = graph.invoke(Command(resume={"approved": False, "feedback": "try again"}), cfg)
    assert result["status"] == "rejected" and "revisions" in result["error"]
    assert sandbox.calls == 0
