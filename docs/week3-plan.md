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
| 19 ✅ | **Real runs** on `adult` (local and MCP) and `credit-g`, compared with the week 1–2 run; fix what they expose | See "Real-run results" below |

## Real-run results (2026-12-04, Groq `gpt-oss-120b` with `qwen3.8-27b` fallback)

| Run | Tools | Route | Code attempts | Critic | Linear / LightGBM ROC-AUC | Lift vs linear | LLM calls, tokens |
|---|---|---|---|---|---|---|---|
| adult, week 1–2 (baseline) | local | single agent | 3 (2 crashes) | — | 0.905 / 0.928 | 0.023 | 5, 17k |
| adult #1 | local | crashed in the Critic: all models rate-limited, then Gemini auth error | 2 | — | — | — | — |
| adult #2 | local | … critic → **revise** → modeling → critic → report | 2 (1 per round) | revise (verified: LightGBM ignored the plan's class weighting), then accept | 0.887 / 0.929 | 0.042 ⚠ | 7, 26k |
| adult #3 | mcp | … critic → report | 2: `LINEAR_UNSCALED` sent attempt 1 back | accept | 0.900 / 0.930 | 0.030 | 6, 23k |
| adult #4 (final) | mcp | … critic → report | 1 | accept (2 minor notes) | 0.899 / 0.929 | 0.031 | 5, 16k |
| credit-g | local | … critic → report | 2 (unclosed code fence) | accept; a "blocker" with unverifiable evidence discarded | 0.781 / 0.768 (linear best; `OVERFIT_GAP` on LightGBM: train 1.0) | 0 | 7, 23k; waited 64 s for a rate limit |

What the real runs found, and what was changed because of them:

1. **Rate limits and a bad fallback key crashed run #1** with no record. Now the LLM layer
   waits for the rate-limit window when every model is busy, skips models that fail auth
   for the rest of the run, and any outage ends the run as `failed` *with* a run record.
   (credit-g: waited 64 s, skipped Gemini, finished.)
2. **An unscaled linear baseline inflated the lift** (run #2: 0.887 instead of ~0.90, lift
   0.042 instead of ~0.03). Neither the rule checks nor the Critic caught it. New static
   check `LINEAR_UNSCALED` (error → code sent back; it fired on run #3) and the planner is
   now told the baseline must be scaled.
3. **The report contradicted the code** (run #2: "no explicit de-duplication" although the
   script dropped duplicates). The reporter never sees the code, so it now gets computed
   `how_warnings_were_handled` facts, and the claim checker flags `CONTRADICTS_FACTS`.
4. **A wrong minor Critic note reached the summary** as an "open issue". Only unresolved
   blocking issues go to the reporter now; minor notes stay in the report's Critic section.
5. **Missing steps can't be quoted from code** (run #3 kept duplicates; the Critic's correct
   issue quoted the profile warning and was discarded). The Critic may now quote the
   warnings it was shown; rule check `DUPLICATES_KEPT` added; the planner is told to drop
   exact duplicates.
6. An unclosed ```` ```python ```` fence was executed as code (credit-g attempt 1);
   `extract_code` now strips unclosed fences.

Known limits: evidence verification proves a quote exists, not that the complaint is right
(why minor issues never block); the claim checker covers numbers and three kinds of
statement, not every possible false sentence; the free models still repeat contract
mistakes, which the rule checks catch at the cost of an extra attempt.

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
