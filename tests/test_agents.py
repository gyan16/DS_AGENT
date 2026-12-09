"""Weeks 3-4 agents: Features spec, Critic (evidence + send-back loop), Supervisor routing,
Report claim checks. Scripted LLM + fake sandbox: no Docker, no key."""

import json

import pandas as pd
import pytest

from dsagent.agents.critic import assess, evidence_found
from dsagent.agents.features import normalize_spec
from dsagent.agents.supervisor import END, decide
from dsagent.graph import build_graph
from dsagent.run import execute_run
from dsagent.sandbox.runner import SandboxResult
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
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

# evidence copied from FIXED_CODE, so the Critic's issue is verifiable
REAL_ISSUE = {"severity": "major", "category": "overfitting",
              "problem": "train scores are not computed, overfitting cannot be checked",
              "evidence": "s = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')",
              "fix": "use cross_validate(..., return_train_score=True) and report train_mean"}
CRITIC_REVISE = json.dumps({"verdict": "revise", "issues": [REAL_ISSUE]})
CRITIC_MADE_UP = json.dumps({"verdict": "revise", "issues": [{
    "severity": "blocker", "category": "leakage", "problem": "scaler fitted on all data",
    "evidence": "scaler.fit(X_full)", "fix": "fit inside the pipeline"}]})


# ------------------------------------------------------------------ Features agent

@pytest.fixture
def leaky_profile():
    df = pd.DataFrame({
        "customer_id": range(200),
        "age": [20 + i % 50 for i in range(200)],
        "plan": [["a", "b", "c"][(i // 2) % 3] for i in range(200)],
        "constant": [1] * 200,
        "churned": [i % 2 for i in range(200)],
    })
    df["churn_flag_copy"] = df["churned"]
    return profile_dataset(df, "churned")


def test_spec_forces_drops_whatever_the_llm_says(leaky_profile):
    raw = {"use_columns": ["customer_id", "age", "plan", "churned", "churn_flag_copy", "ghost"],
           "drop": [{"column": "nope", "reason": "?"}],
           "derived": [{"name": "age_x_target", "formula": "age * churned"},
                       {"name": "age_sq", "formula": "age ** 2"}]}
    spec = normalize_spec(raw, leaky_profile, {"exclude_columns": ["plan"]})

    assert spec["use_columns"] == ["age"]
    dropped = {d["column"]: d["reason"] for d in spec["drop"]}
    assert "ID_LIKE" in dropped["customer_id"]
    assert "LEAKAGE_SUSPECT" in dropped["churn_flag_copy"]
    assert "CONSTANT" in dropped["constant"]
    assert "plan" in dropped["plan"]
    assert [d["name"] for d in spec["derived"]] == ["age_sq"]
    enforced = " | ".join(spec["enforced"])
    for text in ("target from use_columns", "'ghost'", "'nope'", "age_x_target"):
        assert text in enforced
    # every non-target column is either used or dropped
    assert set(spec["use_columns"]) | set(dropped) == set(leaky_profile["columns"]) - {"churned"}


def test_spec_defaults_when_llm_gives_nothing(leaky_profile):
    spec = normalize_spec(None, leaky_profile, None)
    assert spec["use_columns"] == ["age", "plan"]
    assert len(spec["enforced"]) == 3  # the forced drops are recorded, nothing else
    assert not any("use_columns" in e for e in spec["enforced"])


# ------------------------------------------------------------------ Critic agent

def test_evidence_must_be_found_verbatim():
    code = "pipe = make_pipeline(StandardScaler(), LogisticRegression())\nscaler.fit(X)"
    assert evidence_found("make_pipeline(StandardScaler(),   LogisticRegression())", [code])
    assert evidence_found("`scaler.fit(X)`", [code])
    assert not evidence_found("scaler.fit(X_full)", [code])
    assert not evidence_found("X", [code])  # too short to count
    # shortened with "...": every piece must appear, in order, in one source
    assert evidence_found("pipe = make_pipeline(...LogisticRegression())", [code])
    assert not evidence_found("LogisticRegression() ... pipe = make_pipeline(", [code])


def test_assess_only_verified_major_issues_block():
    raw = {"verdict": "revise", "issues": [
        REAL_ISSUE,
        {"severity": "blocker", "evidence": "made up", "problem": "?"},
        {"severity": "minor", "evidence": "DummyClassifier()", "problem": "fine"},
        {"severity": "catastrophic", "evidence": "", "problem": "bad severity"},
    ]}
    out = assess(raw, code=FIXED_CODE, metrics=VALID_METRICS, plan=None, feature_spec=None)
    assert [i["verified"] for i in out["issues"]] == [True, False, True, False]
    assert out["issues"][3]["severity"] == "minor"
    assert out["blocking"] == [out["issues"][0]]
    assert assess(None, code="", metrics={}, plan=None, feature_spec=None)["parse_error"]


def test_critic_sends_work_back_then_accepts(csv_path, tmp_path):  # noqa: F811
    sandbox = MetricsSandbox(tmp_path)
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_REVISE, FIXED_CODE, CRITIC_OK, SUMMARY])
    final = build_graph(llm, sandbox).invoke(inputs(csv_path))

    assert final["status"] == "done"
    assert [r["decision"] for r in final["critic_reviews"]] == ["revise", "accept"]
    assert sandbox.calls == 2 and final["final_attempt"] == 2
    assert [h["round"] for h in final["history"]] == [1, 2]
    revise_prompt = llm.prompts[4][-1]["content"]
    assert "sent it back" in revise_prompt and "return_train_score" in revise_prompt
    assert "import json" in revise_prompt  # it saw its own accepted script
    assert [t["to"] for t in final["trace"]] == [
        "profiling", "planner", "features", "modeling_code", "critic",
        "modeling_code", "critic", "report", "END"]


def test_issue_without_evidence_cannot_block(csv_path, tmp_path):  # noqa: F811
    sandbox = MetricsSandbox(tmp_path)
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_MADE_UP, SUMMARY])
    final = build_graph(llm, sandbox).invoke(inputs(csv_path))

    assert final["status"] == "done" and sandbox.calls == 1
    review = final["critic_reviews"][0]
    assert review["decision"] == "accept" and review["raw_verdict"] == "revise"
    assert review["issues"][0]["verified"] is False


def test_critic_round_limit_leaves_issues_unresolved(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_REVISE, FIXED_CODE, CRITIC_REVISE,
                       SUMMARY])
    final = build_graph(llm, MetricsSandbox(tmp_path), max_critic_rounds=1).invoke(
        inputs(csv_path))

    assert final["status"] == "done"
    reviews = final["critic_reviews"]
    assert [r["decision"] for r in reviews] == ["revise", "accept"]
    assert reviews[-1]["unresolved"][0]["category"] == "overfitting"
    assert "unresolved_issues" in llm.prompts[-1][-1]["content"]  # the report is told


class FirstOkThenFailingSandbox(MetricsSandbox):
    def run(self, code, data_dir=None, timeout_s=None):
        res = super().run(code, data_dir)
        if self.calls > 1:
            res.exit_code, res.stderr = 1, "NameError: name 'cross_validate' is not defined"
        return res


def test_failed_revision_keeps_reviewed_results(csv_path, tmp_path):  # noqa: F811
    revised = FIXED_CODE.replace("import json", "import json  # revised")
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_REVISE, revised, revised, SUMMARY])
    out = execute_run(data_path=csv_path, target="target", goal="g", llm=llm,
                      sandbox=FirstOkThenFailingSandbox(tmp_path), runs_dir=tmp_path / "runs",
                      max_code_retries=1)

    st = out.state
    assert out.status == "done" and st["revision_failed"] is True
    assert st["final_attempt"] == 1 and [h["ok"] for h in st["history"]] == [True, False, False]
    rec = json.loads((out.run_dir / "run.json").read_text())
    assert rec["final_attempt"] == 1 and rec["revision_failed"] is True
    assert "# revised" not in (out.run_dir / "code/final.py").read_text()
    assert (out.run_dir / "code/attempt_3.py").exists()
    critic_info = json.loads(llm.prompts[-1][-1]["content"].split("Critic: ")[1])
    assert critic_info["last_revision_failed"] and critic_info["unresolved_issues"]
    assert "previously reviewed script" in (out.run_dir / "report.md").read_text()


class DroppedColumnSandbox(MetricsSandbox):
    """First script uses a column the feature spec dropped; the second one doesn't."""

    def __init__(self, tmp):
        bad = {**VALID_METRICS, "features_used": ["mean radius", "mean area"]}
        super().__init__(tmp, outputs=[bad, VALID_METRICS])


def test_spec_violation_sends_code_back(csv_path, tmp_path):  # noqa: F811
    features = json.dumps({"drop": [{"column": "mean area", "reason": "redundant"}]})
    llm = ScriptedLLM([PLAN, features, FIXED_CODE, FIXED_CODE, CRITIC_OK, SUMMARY])
    final = build_graph(llm, DroppedColumnSandbox(tmp_path)).invoke(inputs(csv_path))
    assert final["status"] == "done" and final["attempts"] == 2
    assert final["history"][0]["checks"][0]["code"] == "SPEC_VIOLATION"
    assert "mean area" not in final["feature_spec"]["use_columns"]


# ------------------------------------------------------------------ Report agent

BAD_SUMMARY = ("LightGBM is statistically significantly better, reaching 0.777. "
               "No warnings were raised.")


# LightGBM best, but its gain over the linear model is noise: the paired test says so
NOISY_GAIN = {**VALID_METRICS, "best_model": "lightgbm", "models": {
    **VALID_METRICS["models"],
    "lightgbm": {"mean": 0.992, "std": 0.01, "train_mean": 1.0,
                 "fold_scores": [1.0, 0.97, 1.0, 0.99, 1.0]}}}


def test_report_rewritten_when_claims_fail(csv_path, tmp_path):  # noqa: F811
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, BAD_SUMMARY, SUMMARY])
    final = build_graph(llm, MetricsSandbox(tmp_path, [NOISY_GAIN])).invoke(inputs(csv_path))
    assert final["summary"] == SUMMARY and final["report_checks"] == []
    rewrite_prompt = llm.prompts[-1][-1]["content"]
    assert "UNSUPPORTED_NUMBER" in rewrite_prompt and "0.777" in rewrite_prompt
    assert "SIGNIFICANCE_CLAIM" in rewrite_prompt


def test_unfixed_claims_are_shown_in_the_report(csv_path, tmp_path):  # noqa: F811
    out = execute_run(data_path=csv_path, target="target", goal="g",
                      llm=ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, BAD_SUMMARY,
                                       BAD_SUMMARY]),
                      sandbox=MetricsSandbox(tmp_path, [NOISY_GAIN]), runs_dir=tmp_path / "runs")
    assert {c["code"] for c in out.state["report_checks"]} >= {"UNSUPPORTED_NUMBER",
                                                               "SIGNIFICANCE_CLAIM"}
    report = (out.run_dir / "report.md").read_text()
    assert "## Claims the checker could not verify" in report and "0.777" in report
    assert "## Is the gain real?" in report and "| lightgbm vs linear |" in report
    assert "## What drives the predictions (lightgbm)" in report and "`mean radius`" in report


# ------------------------------------------------------------------ Supervisor

def test_supervisor_routing_order():
    s: dict = {}
    assert decide(s, require_approval=True)[0] == "profiling"
    s["profile"] = {}
    assert decide(s, require_approval=True)[0] == "planner"
    s["plan"] = {}
    assert decide(s, require_approval=True)[0] == "approve_plan"
    assert decide(s, require_approval=False)[0] == "features"
    s["plan_feedback"] = "use pr_auc"
    assert decide(s, require_approval=True)[0] == "planner"
    s.update(plan_feedback="", plan_approved=True, feature_spec={}, needs_modeling=True)
    assert decide(s, require_approval=True)[0] == "modeling_code"
    s.update(needs_modeling=False, metrics={"m": 1}, final_attempt=1)
    assert decide(s, require_approval=True)[0] == "critic"
    s["reviewed_attempt"] = 1
    assert decide(s, require_approval=True)[0] == "report"
    s["status"] = "done"
    assert decide(s, require_approval=True) == (END, "run is done")


def test_budget_stop_ends_the_run(csv_path, tmp_path):  # noqa: F811
    from dsagent.config import Budgets

    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK], Budgets(max_llm_calls_per_run=4))
    final = build_graph(llm, MetricsSandbox(tmp_path)).invoke(inputs(csv_path))
    assert final["status"] == "budget_exceeded" and "summary" not in final
    assert final["trace"][-1] == {"to": "END", "reason": "run is budget_exceeded"}


def test_failed_sandbox_result_type():
    # the graph only relies on these SandboxResult fields (MCP client builds the same)
    r = SandboxResult(exit_code=0, stdout="", stderr="", timed_out=False, oom_killed=False,
                      duration_s=0.0, output_dir=__import__("pathlib").Path("."))
    assert r.ok


def test_llm_outage_fails_cleanly_with_a_record(csv_path, tmp_path, monkeypatch):  # noqa: F811
    from dsagent.llm import AllModelsFailed

    class DownAfterCode(ScriptedLLM):
        def complete(self, messages, **kwargs):
            if kwargs.get("role") == "critic":
                raise AllModelsFailed("groq/a: RateLimitError")
            return super().complete(messages, **kwargs)

    out = execute_run(data_path=csv_path, target="target", goal="g",
                      llm=DownAfterCode([PLAN, FEATURES, FIXED_CODE]),
                      sandbox=MetricsSandbox(tmp_path), runs_dir=tmp_path / "runs")
    assert out.status == "failed" and "No LLM could answer in critic" in out.state["error"]
    rec = json.loads((out.run_dir / "run.json").read_text())
    assert rec["status"] == "failed" and rec["final_code"] == "code/final.py"


def test_missing_step_can_be_proven_by_quoting_a_warning():
    issue = {"severity": "major", "category": "evaluation",
             "problem": "duplicate rows are kept and can sit in train and validation folds",
             "evidence": "52 duplicate rows (0.1%); can inflate CV scores", "fix": "drop them"}
    kw = {"code": FIXED_CODE, "metrics": VALID_METRICS, "plan": None, "feature_spec": None}
    assert assess({"issues": [issue]}, **kw)["blocking"] == []
    warnings = '["DUPLICATE_ROWS (None): 52 duplicate rows (0.1%); can inflate CV scores"]'
    assert assess({"issues": [issue]}, **kw, context=[warnings])["blocking"][0]["verified"]
