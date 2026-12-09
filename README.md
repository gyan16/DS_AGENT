# dsagent — an autonomous data science agent you can trust

A multi-agent system for tabular ML on messy business data. It produces a
**validated model plus an audit trail**, and a **Critic** agent checks for
leakage, overfitting, wrong metrics and unsupported claims, and can send work
back for fixes.

**Status:** weeks 1–8 done: supervisor + Profiling / Features / Modeling / Critic / Report agents, report claim checks, MCP servers, a paired significance test, an AutoGluon reference, MLflow tracking, a planted-trap evaluation and a Streamlit UI. See `docs/week5-plan.md` (earlier: `docs/week3-plan.md`, `docs/week1-plan.md`).

## Architecture
Supervisor → Profiling → Planner → (human approval) → Features → Modeling → Critic
(can send back → Modeling) → Report.
LangGraph with checkpointing; agent code runs in a Docker sandbox with no network.
The Critic's issues only count when their quoted evidence is found in the code or results,
and the report's numbers and claims are checked against the metrics before it is saved.
The tools are also MCP servers (`dsagent mcp data|sandbox`).

## Docs
- `docs/decisions.md` — every tool/API decision and why
- `docs/week5-plan.md` — weeks 5–8 (current): significance, AutoML, MLflow, evaluation, UI
- `docs/week3-plan.md` — weeks 3–4
- `docs/week1-plan.md` — weeks 1–2
- `docs/run-adult-20261203.pdf` — what the agent did on its first real run

## Setup
```bash
uv sync
cp .env.example .env   # add free Gemini / Groq keys
uv run pytest          # sandbox tests need Docker running
```
Behind a TLS-intercepting proxy (e.g. a cloud dev box), set `DSAGENT_BUILD_CA=/path/to/ca.pem`
so the sandbox image can be built.

## Usage
```bash
# Development datasets from OpenML (credit-g, adult, diamonds) -> data/<name>/
uv run dsagent datasets --download

# Data checks only (no LLM): task type, leakage, ID columns, missing values, imbalance
uv run dsagent profile data.csv --target churned

# Full agent: profile -> plan -> you approve (or give feedback) -> code -> sandbox -> report
uv run dsagent run data.csv --target churned
uv run dsagent run data.csv --target churned --auto-approve   # skip the approval step

# Same, but every tool call goes through the MCP servers (subprocesses)
uv run dsagent run data.csv --target churned --tools mcp

# Serve the tools to any MCP client (stdio)
uv run dsagent mcp data --root ./data
uv run dsagent mcp sandbox --root ./data

# Also run the AutoGluon reference on the same folds (own Docker image, cached)
uv run dsagent run data.csv --target churned --automl
uv run dsagent automl data.csv --target churned --metric roc_auc

# Evaluate the agent: N auto-approved runs on a dataset with planted traps
uv run dsagent datasets --traps                 # builds data/adult-traps/
uv run dsagent eval data/adult-traps/adult-traps.csv --target class --runs 3 --automl

# List runs; --track logs them all to MLflow (local sqlite:///mlflow.db)
uv run dsagent runs --track
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

# Web UI: start runs, approve the plan, browse and compare runs
uv run dsagent ui                               # http://localhost:8501

# Re-run a finished run's final code on the same data; checks data hash and metrics match
uv run dsagent replay runs/<run_id>
```

Each run writes `runs/<run_id>/`: `run.json` (audit record: data hash, seed, versions,
LLM usage, plan, approvals, feature spec, every attempt, Critic reviews, report claim checks,
the supervisor's routing), `code/attempt_N.py`, `code/final.py`,
`metrics.json` (with per-fold scores and feature importance), `report.md`, `profile.json`,
`llm_log.jsonl` (every prompt and reply) and the LangGraph checkpoint. `run.json` also holds
the paired test (`significance`) and, with `--automl`, the AutoGluon reference and the gap to it.
