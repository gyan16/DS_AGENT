"""Web UI (weeks 7-8): background jobs with plan approval, and the pages."""

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from dsagent.run import execute_run
from dsagent.ui.jobs import JobRegistry, describe_event
from tests.test_agents import NOISY_GAIN
from tests.test_approval import MetricsSandbox
from tests.test_graph import CRITIC_OK, FEATURES, FIXED_CODE, PLAN, SUMMARY, ScriptedLLM, csv_path  # noqa: F401

APP = str(Path(__file__).parents[1] / "src" / "dsagent" / "ui" / "app.py")


def fake_run(tmp_path, replies=None):
    """A run function with the UI's signature, using a scripted LLM and fake sandbox."""
    def run(*, data_path, target, goal, automl, critic_rounds, **kw):
        llm = ScriptedLLM(replies or [PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY])
        return execute_run(data_path=data_path, target=target, goal=goal, llm=llm,
                           sandbox=MetricsSandbox(tmp_path, [NOISY_GAIN]),
                           runs_dir=tmp_path / "runs", max_critic_rounds=critic_rounds, **kw)
    return run


def _wait(cond, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return
        time.sleep(0.05)
    raise TimeoutError


def test_job_waits_for_the_human_then_finishes(csv_path, tmp_path):  # noqa: F811
    reg = JobRegistry()
    job = reg.start(fake_run(tmp_path), {"data_path": csv_path, "target": "target", "goal": "g",
                                         "automl": False, "critic_rounds": 2})
    _wait(lambda: job.status == "waiting")
    assert job.question["kind"] == "plan_approval" and reg.active() == [job]
    time.sleep(0.3)
    assert job.status == "waiting"  # nothing is approved by default
    job.answer(True)
    _wait(lambda: job.done)
    assert job.status == "finished" and job.outcome.status == "done"
    assert job.outcome.state["approvals"][0]["approved"] is True
    texts = [e["text"] for e in job.events]
    assert any("Profiled" in t for t in texts) and any("Critic reviewed" in t for t in texts)


def test_rejected_with_feedback_then_approved(csv_path, tmp_path):  # noqa: F811
    reg = JobRegistry()
    job = reg.start(fake_run(tmp_path, [PLAN, PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY]),
                    {"data_path": csv_path, "target": "target", "goal": "g", "automl": False,
                     "critic_rounds": 2})
    _wait(lambda: job.status == "waiting")
    job.answer(False, "use pr_auc")
    _wait(lambda: job.status == "waiting" and job.question["revision"] == 1)
    job.answer(True)
    _wait(lambda: job.done)
    assert [a["approved"] for a in job.outcome.state["approvals"]] == [False, True]


def test_crash_is_reported():
    reg = JobRegistry()

    def boom(**kw):
        raise RuntimeError("no docker")
    job = reg.start(boom, {}, approve=False)
    _wait(lambda: job.done)
    assert job.status == "crashed" and "no docker" in job.error


def test_describe_event():
    assert describe_event("critic", {"critic_reviews": [
        {"decision": "revise", "issues": [{"verified": True}, {"verified": False}]}]}) \
        == "Critic reviewed the results: revise (1 verified issue(s))"
    assert describe_event("modeling_execute", {"history": [{"attempt": 2, "ok": True}]}) \
        .endswith("(attempt 2): ok")


@pytest.fixture
def ui_dirs(tmp_path, monkeypatch, csv_path):  # noqa: F811
    monkeypatch.setenv("DSAGENT_DATA_DIR", str(csv_path.parent.parent))
    monkeypatch.setenv("DSAGENT_RUNS_DIR", str(tmp_path / "runs"))
    return tmp_path


def test_pages_render(ui_dirs, csv_path):  # noqa: F811
    fake_run(ui_dirs)(data_path=csv_path, target="target", goal="g", automl=False,
                      critic_rounds=2)
    for page, title in (("new", "New run"), ("runs", "Runs"), ("compare", "Compare")):
        at = AppTest.from_file(APP, default_timeout=30)
        at.session_state["_page"] = page
        at.run()
        assert not at.exception, (page, at.exception)
        assert at.title[0].value == title


def test_runs_page_shows_the_run(ui_dirs, csv_path):  # noqa: F811
    out = fake_run(ui_dirs)(data_path=csv_path, target="target", goal="g", automl=False,
                            critic_rounds=2)
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["_page"] = "runs"
    at.run()
    assert not at.exception, at.exception
    md = " ".join(m.value for m in at.markdown)
    assert out.run_id in " ".join(s.value for s in at.subheader)
    assert "Score on each CV fold" in md and "What drives lightgbm" in md
    labels = [m.label for m in at.metric]
    assert "Paired test vs linear" in labels and "Gap to AutoML" in labels


def test_new_run_page_starts_and_approves(ui_dirs, csv_path):  # noqa: F811
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["_run_fn"] = fake_run(ui_dirs)
    at.session_state["_page"] = "new"
    at.run()
    start = next(b for b in at.button if b.label == "Start run")
    start.click().run()
    assert not at.exception, at.exception
    _wait(lambda: (at.run() or True) and any(b.label == "Approve" for b in at.button), 30)
    next(b for b in at.button if b.label == "Approve").click().run()
    _wait(lambda: (at.run() or True) and any("finished" in m.value for m in at.markdown), 30)
    assert any(s.value.startswith("Run ") for s in at.subheader)
