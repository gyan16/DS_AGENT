"""Agent loop tests with a scripted (fake) LLM: no API key, no quota.

The end-to-end test runs the scripted code in the REAL Docker sandbox, so the
error -> traceback -> fix -> success path is exercised for real.
"""

import json
import sqlite3
from pathlib import Path

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from sklearn.datasets import load_breast_cancer

from dsagent.config import Budgets, ModelRoute
from dsagent.graph import build_graph, extract_code, extract_json
from dsagent.llm import LLMClient
from dsagent.sandbox.runner import SandboxResult

ROUTE = ModelRoute(primary="gemini/fake")

PLAN = json.dumps({
    "task_type": "binary", "metric": "roc_auc", "validation": "5-fold stratified CV",
    "exclude_columns": [], "steps": ["baselines", "lightgbm"], "risks": [],
})

BUGGY_CODE = """```python
import pandas as pd
df = pd.read_csv('/data/cancer.csv')
y = df['Target']   # wrong column name -> KeyError
```"""

FIXED_CODE = """```python
import json
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('/data/cancer.csv')
y, X = df['target'], df.drop(columns=['target'])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    'dummy': DummyClassifier(),
    'linear': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    'lightgbm': LGBMClassifier(random_state=42, verbose=-1, n_jobs=1),
}
res = {}
for name, model in models.items():
    s = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    res[name] = {'mean': float(s.mean()), 'std': float(s.std()),
                 'fold_scores': [float(x) for x in s]}
    print(name, round(s.mean(), 4))
best = max(res, key=lambda k: res[k]['mean'])
fitted = models[best].fit(X, y)
coef = getattr(fitted, 'feature_importances_', None)
if coef is None:
    coef = abs(fitted[-1].coef_[0])
imp = dict(sorted(zip(X.columns, map(float, coef)), key=lambda kv: -kv[1])[:15])
json.dump({'metric': 'roc_auc', 'higher_is_better': True, 'cv_folds': 5, 'models': res,
           'best_model': best, 'n_rows_used': len(df), 'features_used': list(X.columns),
           'feature_importance': imp},
          open('/output/metrics.json', 'w'))
```"""

SUMMARY = "Logistic regression and LightGBM both beat the dummy baseline on ROC-AUC."
FEATURES = json.dumps({"drop": [], "transforms": [], "derived": [], "notes": "all columns"})
CRITIC_OK = json.dumps({"verdict": "accept", "issues": []})


class ScriptedLLM(LLMClient):
    """Plays back fixed replies in order and records every prompt it was sent."""

    def __init__(self, replies: list[str], budgets: Budgets | None = None):
        super().__init__(ROUTE, budgets or Budgets())
        self.replies = list(replies)
        self.prompts: list[list[dict]] = []

    def complete(self, messages, **kwargs):
        self.usage.check()  # budget is checked before the reply is consumed
        self.prompts.append(messages)
        return super().complete(messages, mock_response=self.replies.pop(0), **kwargs)


class AlwaysFailingSandbox:
    def __init__(self, tmp: Path):
        self.tmp, self.calls = tmp, 0

    def run(self, code, data_dir=None, timeout_s=None):
        self.calls += 1
        out = self.tmp / f"out{self.calls}"
        out.mkdir()
        return SandboxResult(exit_code=1, stdout="", stderr="ValueError: boom",
                             timed_out=False, oom_killed=False, duration_s=0.1,
                             output_dir=out)


@pytest.fixture
def csv_path(tmp_path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    path = data / "cancer.csv"
    load_breast_cancer(as_frame=True).frame.to_csv(path, index=False)
    return path


def inputs(csv_path: Path) -> dict:
    return {"goal": "Predict malignant tumours", "data_path": str(csv_path), "target": "target"}


# ------------------------------------------------------------------ helpers

def test_extract_code_and_json():
    assert extract_code(FIXED_CODE).startswith("import json")
    assert extract_code("print(1)") == "print(1)"
    assert extract_code("```python\nprint(1)\n") == "print(1)"  # unclosed fence
    assert extract_code("```\nprint(1)```") == "print(1)"
    assert extract_json("Sure!\n```json\n{\"a\": 1}\n```")["a"] == 1
    assert extract_json('{"a": {"b": 2}}')["a"]["b"] == 2


# ------------------------------------------------------------------ end to end (real sandbox)

def _docker_ok() -> bool:
    try:
        import docker
        docker.from_env().ping()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _docker_ok(), reason="Docker daemon not available")
def test_error_then_fix_then_success_in_real_sandbox(csv_path, tmp_path):
    from dsagent.sandbox.runner import SandboxRunner

    sandbox = SandboxRunner(timeout_s=120, memory="1g", cpus=1, workspace=tmp_path / "sb")
    sandbox.ensure_image()
    llm = ScriptedLLM([PLAN, FEATURES, BUGGY_CODE, FIXED_CODE, CRITIC_OK, SUMMARY])
    conn = sqlite3.connect(tmp_path / "ckpt.sqlite", check_same_thread=False)
    graph = build_graph(llm, sandbox, max_code_retries=3, checkpointer=SqliteSaver(conn))
    config = {"configurable": {"thread_id": "run-1"}}

    final = graph.invoke(inputs(csv_path), config)

    assert final["status"] == "done", final.get("error")
    assert final["attempts"] == 2
    assert [h["ok"] for h in final["history"]] == [False, True]
    assert "KeyError" in final["history"][0]["stderr_tail"]
    # the retry prompt showed the model its failed code and the traceback
    retry_prompt = llm.prompts[3][-1]["content"]
    assert "KeyError" in retry_prompt and "df['Target']" in retry_prompt
    # metrics come from the executed code, and the baselines are there
    m = final["metrics"]
    assert set(m["models"]) == {"dummy", "linear", "lightgbm"}
    assert m["models"]["dummy"]["mean"] == pytest.approx(0.5)
    assert m["models"]["lightgbm"]["mean"] > 0.95
    assert final["summary"] == SUMMARY
    assert llm.usage.summary()["calls"] == 6
    assert [r["decision"] for r in final["critic_reviews"]] == ["accept"]
    assert [t["to"] for t in final["trace"]] == [
        "profiling", "planner", "features", "modeling_code", "critic", "report", "END"]
    # checkpointed: the run can be inspected (and later resumed) by thread id
    saved = graph.get_state(config).values
    assert saved["status"] == "done" and len(saved["history"]) == 2


# ------------------------------------------------------------------ failure paths (no Docker)

def test_gives_up_after_max_retries(csv_path, tmp_path):
    sandbox = AlwaysFailingSandbox(tmp_path)
    llm = ScriptedLLM([PLAN, FEATURES] + [FIXED_CODE] * 3)
    final = build_graph(llm, sandbox, max_code_retries=2).invoke(inputs(csv_path))

    assert final["status"] == "failed"
    assert sandbox.calls == 3 and final["attempts"] == 3
    assert "escalating to a human" in final["error"]
    assert "summary" not in final


def test_stops_cleanly_at_llm_budget(csv_path, tmp_path):
    sandbox = AlwaysFailingSandbox(tmp_path)
    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, FIXED_CODE], Budgets(max_llm_calls_per_run=3))
    final = build_graph(llm, sandbox, max_code_retries=5).invoke(inputs(csv_path))

    assert final["status"] == "budget_exceeded"
    assert "budget" in final["error"].lower()
    assert sandbox.calls == 1  # plan + features + 1 code call used the budget


def test_missing_metrics_file_counts_as_failure(csv_path, tmp_path):
    class NoMetricsSandbox(AlwaysFailingSandbox):
        def run(self, code, data_dir=None, timeout_s=None):
            res = super().run(code, data_dir)
            res.exit_code, res.stderr = 0, ""
            return res

    llm = ScriptedLLM([PLAN, FEATURES, FIXED_CODE, FIXED_CODE])
    final = build_graph(llm, NoMetricsSandbox(tmp_path), max_code_retries=1).invoke(inputs(csv_path))
    assert final["status"] == "failed"
    assert "did not write /output/metrics.json" in final["error"]
