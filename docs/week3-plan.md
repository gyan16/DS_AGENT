# Weeks 3–4: multi-agent split, the Critic, MCP

Goal: split the single agent into specialised agents under a supervisor, add an LLM
**Critic** that can send work back, check the claims in the written report, and expose the
tools as **MCP servers**. Driven by what the first real run on `adult` got wrong
(`docs/run-adult-20261203.pdf`, section 6): the plan promised steps the code skipped, the
report called a 0.023 gain "statistically meaningful" with no test, and said "no warnings"
when the profiler had raised three.

```
                    ┌──────────────────────── supervisor ────────────────────────┐
                    │  deterministic routing; every decision logged (run.json)   │
                    └────────────────────────────────────────────────────────────┘
   profiling ─► planner ─► [human approves] ─► features ─► modeling ─► critic ─► report
                  ▲              │                            ▲   │       │        │
                  └── feedback ──┘           write→run→fix ≤N └───┘       │        └ claim checks,
                                                              ▲           │          1 rewrite
                                                              └─ revise ──┘ (≤ max_critic_rounds,
                                                                 only on verified evidence)
```

## Tasks

| # | Task | Done when |
|---|------|-----------|
| 11 ✅ | **Supervisor** (`agents/supervisor.py`): routes between agents from the state alone; logs `{to, reason}` per step | Routing order unit-tested; trace in `run.json` |
| 12 ✅ | **Features agent** (`agents/features.py`): LLM feature spec (use / drop / transforms / derived); ID-like, leakage-suspect, constant and plan-excluded columns dropped in code whatever the LLM says | Spec in `run.json`; rule check `SPEC_VIOLATION` sends code back if a dropped column is used |
| 13 ✅ | **Modeling agent**: code follows plan + spec; crash → fix loop per round; Critic feedback → revision round | Tests: fix loop, revision loop, failed revision keeps reviewed results |
| 14 ✅ | **Critic agent** (`agents/critic.py`): LLM review for leakage, evaluation, overfitting, plan gaps; every issue must quote evidence found verbatim in code / metrics / plan / spec; only verified blocker/major issues send work back | Tests: made-up evidence cannot block; round limit leaves issues "unresolved" and the report is told |
| 15 ✅ | **Rule checks extended**: `train_mean` in the contract → `OVERFIT_GAP` warning; feature-spec compliance | Unit tests |
| 16 ✅ | **Report claim checks** (`tools/claims.py`): unsupported numbers, significance claims without a test, "no warnings" contradicting the profile; one rewrite, leftovers shown in `report.md` | Flags exactly the two known problems in the real adult summary, no false alarms on its numbers |
| 17 ✅ | **MCP servers** (`mcp_servers/`): `dsagent-data` (profile, check_metrics, check_report) and `dsagent-sandbox` (run_python, describe); `dsagent mcp data\|sandbox`; `dsagent run --tools mcp` routes the agent's tool calls through stdio subprocesses | Tests over in-memory and real stdio servers, incl. Docker with network blocked; files outside the data root refused |
| 18 ✅ | **Per-role models**: `roles:` in `config/models.yaml` (planner, features, coder, critic, reporter) | Config test |
| 19 ✅ | **Real run** on `adult` with the new agents, compared with the week 1–2 run | See "Real-run results" below |

## Real-run results

_Filled in from the run on 2026-12-04; see the bottom of this file._

## Using the MCP servers from another client

Both servers speak MCP over stdio. For example, in an MCP client config:

```json
{
  "mcpServers": {
    "dsagent-data":    {"command": "uv", "args": ["run", "dsagent", "mcp", "data", "--root", "/path/to/data"]},
    "dsagent-sandbox": {"command": "uv", "args": ["run", "dsagent", "mcp", "sandbox", "--root", "/path/to/data"]}
  }
}
```

`--root` limits which files the tools can read or mount. The sandbox server needs Docker.

## Deliberately not in weeks 3–4
MLflow tracking and AutoGluon baseline (weeks 5–6), UI (weeks 7–8), an LLM supervisor
(decision 15), statistical tests between models (the report is told not to claim
significance instead; a paired test across folds is a candidate for weeks 5–6).
