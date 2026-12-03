# dsagent — an autonomous data science agent you can trust

A multi-agent system for tabular ML on messy business data. It produces a
**validated model plus an audit trail**, and a **Critic** agent checks for
leakage, overfitting, wrong metrics and unsupported claims, and can send work
back for fixes.

**Status:** weeks 1–2, building the single-agent core loop. See `docs/week1-plan.md`.

## Architecture (target)
Supervisor → Profiling → Features → Modeling → Critic (can reject → Modeling) → Report.
LangGraph with checkpointing; agent code runs in a Docker sandbox with no network.

## Docs
- `docs/decisions.md` — every tool/API decision and why
- `docs/week1-plan.md` — current phase

## Setup (once dependencies are approved)
```bash
uv sync
cp .env.example .env   # add free Gemini / Groq keys
uv run pytest
```
