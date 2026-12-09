"""Run record + replay (task 8)."""

import json

import pytest

from dsagent.run import execute_run, replay_run
from tests.test_graph import (  # noqa: F401
    BUGGY_CODE,
    CRITIC_OK,
    FEATURES,
    FIXED_CODE,
    PLAN,
    SUMMARY,
    AlwaysFailingSandbox,
    ScriptedLLM,
    _docker_ok,
    csv_path,
)

GOAL = "Predict malignant tumours"


@pytest.mark.skipif(not _docker_ok(), reason="Docker daemon not available")
def test_record_and_exact_replay(csv_path, tmp_path):  # noqa: F811
    from dsagent.sandbox.runner import SandboxRunner

    sandbox = SandboxRunner(timeout_s=120, memory="1g", cpus=1, workspace=tmp_path / "sb")
    sandbox.ensure_image()
    decisions = []

    def approver(question):
        decisions.append(question)
        return {"approved": True}

    out = execute_run(data_path=csv_path, target="target", goal=GOAL,
                      llm=ScriptedLLM([PLAN, FEATURES, BUGGY_CODE, FIXED_CODE, CRITIC_OK,
                                        SUMMARY]),
                      sandbox=sandbox, runs_dir=tmp_path / "runs", approver=approver)

    assert out.status == "done" and len(decisions) == 1
    d = out.run_dir
    for name in ("run.json", "profile.json", "metrics.json", "report.md", "checkpoint.sqlite",
                 "code/attempt_1.py", "code/attempt_2.py", "code/final.py"):
        assert (d / name).exists(), name
    assert "df['Target']" in (d / "code/attempt_1.py").read_text()

    rec = json.loads((d / "run.json").read_text())
    assert rec["status"] == "done" and rec["seed"] == 42
    assert len(rec["data"]["sha256"]) == 64 and rec["data"]["n_rows"] == 569
    assert rec["llm"]["calls"] == 6 and len(rec["llm"]["calls_detail"]) == 6
    assert rec["final_attempt"] == 2 and rec["critic_reviews"][0]["decision"] == "accept"
    assert rec["routing"][0]["to"] == "profiling" and rec["feature_spec"]["use_columns"]
    assert rec["sandbox"]["image_id"].startswith("sha256:")
    assert rec["sandbox"]["limits"]["network"] == "none"
    assert rec["host_versions"]["lightgbm"]
    assert [a["ok"] for a in rec["attempts"]] == [False, True]
    assert rec["approvals"][0]["approved"] is True

    report = (d / "report.md").read_text()
    assert "| lightgbm" in report and "Seed: 42" in report

    # Replay: same code + same data in a fresh container -> identical metrics
    replay = replay_run(d, sandbox)
    assert replay["data_matches"] and replay["execution_ok"] and replay["metrics_match"]

    # Changed data is detected
    lines = csv_path.read_text().splitlines()
    lines[1] = "9" + lines[1]  # alter one value in the first data row
    csv_path.write_text("\n".join(lines) + "\n")
    assert replay_run(d, sandbox)["data_matches"] is False


def test_failed_run_still_recorded(csv_path, tmp_path):  # noqa: F811
    out = execute_run(data_path=csv_path, target="target", goal=GOAL,
                      llm=ScriptedLLM([PLAN, FEATURES, FIXED_CODE, FIXED_CODE]),
                      sandbox=AlwaysFailingSandbox(tmp_path), runs_dir=tmp_path / "runs",
                      max_code_retries=1)
    assert out.status == "failed"
    rec = json.loads((out.run_dir / "run.json").read_text())
    assert rec["final_code"] is None and rec["metrics"] is None
    assert len(rec["attempts"]) == 2 and "escalating" in rec["error"]
    assert not (out.run_dir / "code/final.py").exists()
    assert "## Error" in (out.run_dir / "report.md").read_text()
    with pytest.raises(ValueError):
        replay_run(out.run_dir, AlwaysFailingSandbox(tmp_path / "x"))
    # every prompt and reply is kept, and each attempt keeps its printed output
    log = [json.loads(line) for line in (out.run_dir / "llm_log.jsonl").read_text().splitlines()]
    assert [e["role"] for e in log] == ["planner", "features", "coder", "coder"]
    assert log[2]["reply"] == FIXED_CODE and log[2]["messages"][0]["role"] == "system"
    assert "stdout_tail" in rec["attempts"][0]
