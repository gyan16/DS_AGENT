# Weeks 1–2: core loop

Goal: one LangGraph agent that takes a CSV and a target column, profiles the
data, writes and runs modeling code **inside a Docker sandbox**, recovers from
errors, and saves a reproducible run record. No multi-agent split yet.

```
 user goal ─► plan ─► [human approves plan] ─► write code ─► run in sandbox
                                                   ▲                │
                                                   └─ error? retry ≤N ┘
                                                                    │ ok
                                                   record run ◄─────┘ ─► done / budget hit
```

## Tasks

| # | Task | Done when |
|---|------|-----------|
| 1 ✅ | Project setup: uv, config, `.env`, lint, pytest | `uv run pytest` passes |
| 2 ✅ | **LLM layer** (`llm.py`): LiteLLM router, Gemini → Groq fallback, token/call counter, budget cap | Mocked test passes; one real call to Gemini works |
| 3 ✅ | **Sandbox** (`sandbox/`): image with pandas/sklearn/lightgbm; runner with no network, CPU/mem/pids limits, timeout, read-only data mount, output dir | Test proves: network blocked, timeout kills, memory cap enforced |
| 4 ✅ | **Profiling tool**: schema, missing values, cardinality, ID-like columns, target-leakage hints, class balance | JSON profile; planted leaks flagged, no false alarms on clean data |
| 5 ✅ | **LangGraph loop**: state, nodes (plan, code, execute, reflect), SQLite checkpointer, retry ≤N then escalate | Agent finishes on a clean dataset (tested with scripted LLM + real sandbox; real Gemini run pending) |
| 6 ✅ | **Human checkpoint**: `interrupt()` for plan approval | Run pauses, resumes after approval |
| 7 ✅ | **Baseline modeling**: dummy → linear → LightGBM, with cross-validation | Agent reports CV scores for all three |
| 8 ✅ | **Run record**: generated code, data hash, seeds, package versions, LLM calls/tokens | `runs/<id>/` can be replayed |
| 9 | Dev datasets: 3 small OpenML tasks (e.g. `credit-g`, `adult`, one regression) | Scripted download |
| 10 ✅ | CLI: `dsagent run data.csv --target y` | Works end to end |

## Deliberately not in weeks 1–2
Multi-agent split and the Critic (weeks 3–4), MCP servers (weeks 3–4),
MLflow (weeks 5–6), AutoGluon baseline (weeks 5–6), UI (weeks 7–8).
