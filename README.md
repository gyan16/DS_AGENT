# dsagent — an autonomous data science agent you can trust

A multi-agent system for tabular ML on messy business data. It produces a
**validated model plus an audit trail**, and a **Critic** agent checks for
leakage, overfitting, wrong metrics and unsupported claims, and can send work
back for fixes.

**Status:** weeks 3–4 done: supervisor + Profiling / Features / Modeling / Critic / Report agents, report claim checks, MCP servers. See `docs/week3-plan.md` (weeks 1–2: `docs/week1-plan.md`).

## Architecture
Supervisor → Profiling → Planner → (human approval) → Features → Modeling → Critic
(can send back → Modeling) → Report.
LangGraph with checkpointing; agent code runs in a Docker sandbox with no network.
The Critic's issues only count when their quoted evidence is found in the code or results,
and the report's numbers and claims are checked against the metrics before it is saved.
The tools are also MCP servers (`dsagent mcp data|sandbox`).

## Docs
- `docs/decisions.md` — every tool/API decision and why
- `docs/week3-plan.md` — weeks 3–4 (current)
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

# Re-run a finished run's final code on the same data; checks data hash and metrics match
uv run dsagent replay runs/<run_id>
```

Each run writes `runs/<run_id>/`: `run.json` (audit record: data hash, seed, versions,
LLM usage, plan, approvals, feature spec, every attempt, Critic reviews, report claim checks,
the supervisor's routing), `code/attempt_N.py`, `code/final.py`,
`metrics.json`, `report.md`, `profile.json` and the LangGraph checkpoint.
