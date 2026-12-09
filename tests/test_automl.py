"""AutoGluon reference baseline (weeks 5-6)."""

import json

import docker
import pandas as pd
import pytest

from dsagent import automl
from dsagent.run import execute_run, sha256_file
from dsagent.sandbox.runner import SandboxResult
from dsagent.tools.profiling import profile_dataset
from tests.test_approval import VALID_METRICS, MetricsSandbox
from tests.test_graph import CRITIC_OK, FEATURES, FIXED_CODE, PLAN, SUMMARY, ScriptedLLM, csv_path  # noqa: F401


def _profile(target="y", task="binary", warnings=()):
    return {"target": target, "target_info": {"task_type": task}, "warnings": list(warnings)}


def test_reference_config_follows_profile_and_metric():
    prof = _profile(warnings=[
        {"code": "ID_LIKE", "column": "id"}, {"code": "LEAKAGE_SUSPECT", "column": "leak"},
        {"code": "DUPLICATE_ROWS", "column": None}, {"code": "REDUNDANT_COLUMNS", "column": "x"}])
    cfg = automl.reference_config(prof, "d.csv", "neg_log_loss")
    assert cfg["drop_columns"] == ["id", "leak"] and cfg["drop_duplicates"]
    assert cfg["metric"] == "log_loss" and not cfg["higher_is_better"]
    assert automl.reference_config(_profile(), "d.csv", "auc")["ag_metric"] == "roc_auc"
    # the evaluation drops planted traps too, so a judgment-only leak can't inflate it
    assert automl.reference_config(prof, "d.csv", None, extra_drops=["bonus", "id"])[
        "drop_columns"] == ["bonus", "id", "leak"]
    assert automl.reference_config(_profile(task="regression"), "d.csv", None)["metric"] == "r2"
    assert automl.reference_config(_profile(task="multiclass"), "d.csv", "roc_auc")["metric"] \
        == "roc_auc_ovr"
    script = automl.build_script(cfg)
    compile(script, "automl", "exec")  # the generated script is valid Python
    assert json.loads(eval(script.split("CFG = json.loads(")[1].split(")\n")[0])) == cfg


def test_compare_gap_and_metric_mismatch():
    ref = {"metric": "roc_auc", "higher_is_better": True, "mean": 0.995, "std": 0.004}
    vs = automl.compare(VALID_METRICS, ref)  # agent best: linear 0.99
    assert vs["comparable"] and vs["gap"] == pytest.approx(0.005) and not vs["within_automl_noise"]
    assert not automl.compare(VALID_METRICS, {**ref, "metric": "r2"})["comparable"]
    assert automl.compare(VALID_METRICS, {"error": "boom"}) is None


class FakeAutoMLRunner:
    def __init__(self, tmp, ok=True):
        self.tmp, self.ok, self.calls = tmp, ok, 0

    def run(self, code, data_dir=None, timeout_s=None):
        self.calls += 1
        out = self.tmp / f"automl{self.calls}"
        out.mkdir(parents=True)
        if self.ok:
            (out / "automl.json").write_text(json.dumps({
                "metric": "roc_auc", "higher_is_better": True, "cv_folds": 5, "mean": 0.993,
                "std": 0.002, "fold_scores": [0.993] * 5, "config": {"presets": "p",
                                                                     "time_limit": 5}}))
        return SandboxResult(exit_code=0 if self.ok else 1, stdout="", stderr="" if self.ok
                             else "MemoryError", timed_out=False, oom_killed=False,
                             duration_s=1.0, output_dir=out)


def test_reference_is_cached(csv_path, tmp_path):  # noqa: F811
    prof = profile_dataset(pd.read_csv(csv_path), "target")
    runner = FakeAutoMLRunner(tmp_path)
    kw = {"data_sha256": sha256_file(csv_path), "cache_dir": tmp_path / "cache"}
    first = automl.run_reference(csv_path, prof, "roc_auc", runner, **kw)
    second = automl.run_reference(csv_path, prof, "roc_auc", runner, **kw)
    assert runner.calls == 1 and not first["cached"] and second["cached"]
    assert second["mean"] == first["mean"]
    failed = automl.run_reference(csv_path, prof, "pr_auc", FakeAutoMLRunner(tmp_path / "x",
                                                                            ok=False), **kw)
    assert "MemoryError" in failed["error"]


@pytest.mark.parametrize("ok", [True, False])
def test_run_record_has_the_reference(csv_path, tmp_path, ok):  # noqa: F811
    runner = FakeAutoMLRunner(tmp_path / "r", ok=ok)

    def reference(path, profile, metric, sha):
        return automl.run_reference(path, profile, metric, runner, data_sha256=sha)

    out = execute_run(data_path=csv_path, target="target", goal="g",
                      llm=ScriptedLLM([PLAN, FEATURES, FIXED_CODE, CRITIC_OK, SUMMARY]),
                      sandbox=MetricsSandbox(tmp_path), runs_dir=tmp_path / "runs",
                      reference=reference)
    rec = json.loads((out.run_dir / "run.json").read_text())
    report = (out.run_dir / "report.md").read_text()
    assert "## Agent vs AutoML reference" in report
    if ok:
        assert rec["vs_automl"]["gap"] == pytest.approx(0.003)
        assert "AutoML is better" in report
    else:
        assert rec["vs_automl"] is None and "could not be computed" in report


def _automl_image() -> bool:
    try:
        docker.from_env().images.get(automl.IMAGE)
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _automl_image(), reason="AutoML image not built (dsagent automl ...)")
def test_real_autogluon_in_the_sandbox(csv_path, tmp_path):  # noqa: F811
    prof = profile_dataset(pd.read_csv(csv_path), "target")
    runner = automl.make_runner(memory="2g", workspace=tmp_path / "sb")
    res = automl.run_reference(csv_path, prof, "roc_auc", runner,
                               data_sha256=sha256_file(csv_path), time_limit_s=10)
    assert "error" not in res, res.get("error")
    assert res["cv_folds"] == 5 and len(res["fold_scores"]) == 5
    assert res["mean"] > 0.95 and res["n_rows_used"] == 569  # breast cancer: easy
