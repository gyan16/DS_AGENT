# Weeks 5–8: is the gain real, how good is it, and can a person drive it

Goal: answer the three questions weeks 1–4 left open, and put the agent in front of a person.

1. **Is the gain real?** The report may no longer call a gain "significant" unless a paired
   test computed in code says so.
2. **Is the agent any good?** Lift over its own baselines can't say; an AutoML reference on
   the same folds can, and so can a dataset with planted traps.
3. **Can someone use it without the CLI?** A Streamlit UI where a person starts runs,
   approves the plan, and reads the audit trail.

Plus the record gaps found in the weeks 3–4 review: scripts' stdout, the prompts and replies,
a cap on reply length, and what drives the predictions.

## Tasks

| # | Task | Done when |
|---|------|-----------|
| 20 ✅ | **Run record gaps**: `llm_log.jsonl` (every prompt and reply), sandbox stdout per attempt, `max_output_tokens: 8192` with truncated replies counted | In `run.json` / run folder; tests |
| 21 ✅ | **Per-fold scores and feature importance** in the contract; rule checks `BAD_FOLD_SCORES` (error), `NO_FEATURE_IMPORTANCE` / `BAD_FEATURE_IMPORTANCE` / `ZERO_IMPORTANCE` (warnings) | Unit tests; real runs report both |
| 22 ✅ | **Paired test** (`tools/stats.py`): corrected resampled t-test (Nadeau & Bengio 2003) of the best model vs linear and vs dummy; in the critic's and reporter's inputs; the claim checker allows "significant" only where the *vs linear* comparison says so | Unit tests incl. a noisy gain that must not be called significant |
| 23 ✅ | **AutoGluon reference** (`automl.py`, image `dsagent-automl`): fixed script, same 5 stratified folds and metric, the profiler's forced drops, cached per data hash + settings; `dsagent automl`, `dsagent run --automl`; `vs_automl` in `run.json` and the report | Real AutoGluon test in Docker; real runs on credit-g and adult |
| 24 ✅ | **MLflow** (`tracking.py`): one MLflow run per agent run (params, metrics, fold scores, artifacts), idempotent by run id, never fails a run; `dsagent runs --track` back-fills | Tests on a temp SQLite store |
| 25 ✅ | **Planted-trap evaluation** (`datasets --traps`, `evaluation.py`, `dsagent eval`): adult plus an ID, a 1%-noise copy of the target, a constant and a post-outcome column; N auto-approved runs scored on traps caught, score, lift, significance, gap to AutoML, unverified claims, attempts, tokens | Tests with a scripted agent; real eval below |
| 26 ✅ | **Streamlit UI** (`ui/`, `dsagent ui`): New run (dataset or upload, profile preview, live progress, plan approval with Approve / Revise with feedback / Reject), Runs (summary, models, fold and importance charts, critic, plan, code, trace, LLM calls, report), Compare | AppTest tests; a real Groq run approved and finished through the browser (Playwright) |
| 27 ✅ | **Real runs; fix what they expose** | See below |

## Real-run results (2026-12-09, Groq `gpt-oss-120b` with `qwen3.8-27b` fallback)

| Run | Best, ROC-AUC | Lift vs linear, paired test | AutoGluon (60 s/fold) | Attempts | LLM calls, tokens |
|---|---|---|---|---|---|
| adult (CLI) | LightGBM 0.929 | +0.024, p < 0.001, significant | 0.930 ± 0.002 (gap +0.001) | 1 | 5, 19.5k |
| credit-g (UI, approved in the browser) | linear 0.781 | 0 (linear is best); linear vs dummy +0.265, p = 0.006 | 0.783 ± 0.031 (gap +0.002) | 1 | 5, 22.7k |

The agent is within noise of AutoGluon on both datasets, with a few hundred lines of
readable scikit-learn instead of an ensemble.

### Planted-trap evaluation (`adult-traps`, 3 runs, auto-approved)

Final eval `eval-20261209-165218-cb79c7` (report in `runs/evals/`), after the fixes below:

| Measure | Value |
|---|---|
| Runs finished | 3/3 |
| Traps caught | `customer_id` 3/3, `audit_flag` 3/3, `survey_batch` 3/3 (profiler); **`bonus_paid_next_year` 3/3 (judgment: planner / features)** |
| Best score | LightGBM 0.9290 (0.9283–0.9297) |
| Lift over linear | +0.027, significant in 3/3 runs (p < 0.001) |
| Gap to AutoML (traps dropped from the reference too) | +0.0013 (AutoML better, within its fold std of 0.002) |
| Unverified report claims | 0 |
| Code attempts / Critic revisions | 1.33 / 0 |
| LLM tokens, wall time | 29.4k, 188 s per run |

The first eval (before the fixes) finished 2/3 runs, also 4/4 traps each; the third run
failed after 4 code attempts, and its "gap to AutoML" of +0.036 turned out to be the leak.
A second attempt failed its first run in the feature-importance step and was stopped.

### What the real runs exposed, and the fixes

| Found | Fix |
|---|---|
| AutoGluon filled the sandbox's 256 MB `/tmp` (ENOSPC) on adult | Models saved under `/output`, deleted after each fold |
| Credit-g (UI): the agent's code mapped one-hot names back with `split("_")[0]`, so `checking_status`, `credit_amount` and nine more columns got importance 0, and the summary credited the importances to LightGBM though linear was best | `ZERO_IMPORTANCE` warning; reporter: importances belong to `best_model` (decision 29) |
| Trap eval: mapping encoded names back to columns kept crashing the scripts (`get_feature_names_out` on a log transform, `feature_importances_` called as a function), killing runs whose CV had already worked | Contract prescribes permutation importance of the whole pipeline on the raw columns (one number per source column, no name mapping), inside try/except (decision 30) |
| Trap eval: the AutoML reference only drops the profiler's columns, so it trained on the post-outcome leak the agent rightly dropped, and the "gap to AutoML" (+0.036) was the leak, not the agent | `dsagent eval` drops every planted trap from the reference (`extra_drops`) |
| Trap eval: one run failed after 4 attempts: a syntax error, a missing CV key, then `make_scorer(needs_proba=True)`, removed in scikit-learn 1.6+ | Contract names the library versions and says to use scoring strings |
| The UI only showed runs started in the same browser session; the sidebar kept "waiting for you" after a run finished | Fall back to the latest active run; the sidebar list refreshes itself |

## Open

- Gemini key still invalid (auth error); runs use Groq only and wait on its rate limits.
- 5 folds make the paired test weak for small gains; repeated CV would cost 2–3× the time.
- The UI is single-user and runs jobs in threads of the Streamlit process; a restart loses a
  waiting run (its LangGraph checkpoint is kept, but the UI can't resume it yet).
