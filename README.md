# dsagent — an autonomous data science agent you can trust

A multi-agent system for tabular ML on messy business data. It produces a
**validated model plus an audit trail**, and a **Critic** agent checks for
leakage, overfitting, wrong metrics and unsupported claims, and can send work
back for fixes.

**Status:** weeks 1–2, single-agent core loop (tasks 1–10 done; first real-LLM run on `adult` passed 2026-12-03 on Groq `gpt-oss-120b`: LightGBM ROC-AUC 0.928). See `docs/week1-plan.md`.

## Architecture (target)
Supervisor → Profiling → Features → Modeling → Critic (can reject → Modeling) → Report.
LangGraph with checkpointing; agent code runs in a Docker sandbox with no network.

## Docs
- `docs/decisions.md` — every tool/API decision and why
- `docs/week1-plan.md` — current phase

## Setup
```bash
uv sync
cp .env.example .env   # add free Gemini / Groq keys
uv run pytest          # sandbox tests need Docker running
```

## Usage
```bash
# Development datasets from OpenML (credit-g, adult, diamonds) -> data/<name>/
uv run dsagent datasets --download

# Data checks only (no LLM): task type, leakage, ID columns, missing values, imbalance
uv run dsagent profile data.csv --target churned

# Full agent: profile -> plan -> you approve (or give feedback) -> code -> sandbox -> report
uv run dsagent run data.csv --target churned
uv run dsagent run data.csv --target churned --auto-approve   # skip the approval step

# Re-run a finished run's final code on the same data; checks data hash and metrics match
uv run dsagent replay runs/<run_id>
```

Each run writes `runs/<run_id>/`: `run.json` (audit record: data hash, seed, versions,
LLM usage, plan, approvals, every attempt), `code/attempt_N.py`, `code/final.py`,
`metrics.json`, `report.md`, `profile.json` and the LangGraph checkpoint.
