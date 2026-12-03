"""Prompts for the single-agent loop (weeks 1-2). Kept in one place so they can be
reviewed, versioned and later split per agent (Profiling, Modeling, Critic, ...)."""

SANDBOX_CONTRACT = """\
Your code runs in an isolated Python 3.12 container:
- The dataset is at /data/{dataset_file} (read-only).
- Available libraries: pandas, numpy, scipy, scikit-learn, lightgbm. Nothing else; no pip install.
- There is NO network access.
- Write results to /output/metrics.json (required) as JSON:
  {{"metric": "<name>", "higher_is_better": true|false, "cv_folds": <int>,
    "models": {{"<model name>": {{"mean": <float>, "std": <float>}}, ...}},
    "best_model": "<model name>", "n_rows_used": <int>, "features_used": [<column names>]}}
- "models" MUST contain these three keys, evaluated with the SAME cross-validation splits:
    "dummy"    - sklearn DummyClassifier / DummyRegressor (the floor to beat)
    "linear"   - LogisticRegression / Ridge in a Pipeline with imputation, scaling and
                 one-hot encoding of categoricals
    "lightgbm" - LGBMClassifier / LGBMRegressor (verbose=-1)
  You may add more models after these.
- All preprocessing must happen INSIDE the CV pipeline (no fitting on the full data first).
- Use random_state=42 everywhere. Print short progress lines; no huge outputs.
- Your results are checked automatically: missing baselines, a metric that does not fit
  the task, a wrong best_model, or using the target / ID-like / leakage-flagged / excluded
  columns as features will be rejected.
"""

PLAN_SYSTEM = """\
You are a careful senior data scientist. Given a goal and a dataset profile, write a short,
concrete modeling plan for tabular ML. Respect every profile warning: exclude ID-like and
constant columns, never use features flagged LEAKAGE_SUSPECT, choose a metric that fits the
task and class balance (not plain accuracy on imbalanced data), and always compare against
simple baselines (a dummy model and a linear model) before a gradient-boosted model.

Reply with ONLY a JSON object:
{"task_type": "...", "metric": "...", "validation": "...",
 "exclude_columns": ["..."], "steps": ["..."], "risks": ["..."]}"""

PLAN_USER = """\
Goal: {goal}
Target column: {target}

Dataset profile (JSON):
{profile}"""

PLAN_REVISE = """\
A human reviewer rejected your previous plan.

Previous plan:
{previous_plan}

Reviewer feedback:
{feedback}

Write a revised plan that addresses the feedback. Reply with ONLY the JSON object."""

CODE_SYSTEM ="""\
You write complete, runnable Python scripts that carry out a modeling plan.
Reply with ONLY one ```python code block. No explanations outside it.

""" + SANDBOX_CONTRACT

CODE_USER = """\
Plan (JSON):
{plan}

Target column: {target}
Dataset profile warnings:
{warnings}

Write the full script."""

FIX_USER = """\
Your previous script failed (attempt {attempt} of {max_attempts}).

Previous script:
```python
{code}
```

Execution result:
{result}

Fix the problem and reply with the complete corrected script in one ```python block."""

SUMMARY_SYSTEM = """\
You write a short, honest summary of a modeling run for a business reader.
Only state numbers that appear in the metrics JSON. Mention the baseline comparison,
the chosen metric and why, which columns were excluded and why, and any caveats."""

SUMMARY_USER = """\
Goal: {goal}
Plan: {plan}
Metrics (JSON, produced by the executed code):
{metrics}
Profile warnings: {warnings}"""
