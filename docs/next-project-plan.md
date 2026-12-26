# bankquery (working name): hybrid SQL + document assistant for bank compliance

An assistant that answers numeric questions from a database, rule questions from regulations,
and mixed questions by letting the documents define what the SQL counts. Built in a **new
repo**; this file is the plan only.

**Headline metric:** silent SQL error rate, meaning SQL that runs, returns an answer, raises no
warning, and is wrong.

## Scope

| In | Out (and why) |
|---|---|
| CFPB complaints (2023-2025, no credit reporting), FDIC institutions, Reg Z (12 CFR 1026), Reg E (12 CFR 1005) | Other regulations: more text, no new problem |
| Current regulation text, stored with its version date | "As of" questions: later extension |
| Two roles (analyst, admin), one tenant | Multi-tenancy: not the story here |
| One Postgres for data, vectors and app state | Separate vector DB, Kafka, Kubernetes: no need at this size |

It reports facts and cites rules. It does not give legal advice or call a bank non-compliant.

## Architecture

```
question
   |
[input checks] -> [router] --clarify--> ask one question back
                     |------refuse----> say why
                     |------docs------> [retrieve] --------------------+
                     |------sql-------> [schema context] -> [SQL loop] -+-> [compose] -> [verify] -> answer
                     `------both------> [plan: ordered steps] ---------+
                                         docs step -> typed filter -> sql step
```

**SQL loop:** generate -> parse and policy check -> `EXPLAIN` cost check -> run read-only ->
result checks. Errors go back to generation, at most 2 repairs, then an honest failure.

### Router

Structured output: `route`, `confidence`, `missing` (what is ambiguous), `steps` (for `both`).

- Compare three on the same test set: keyword rules, embeddings + logistic regression, LLM.
- Fallback when unsure: ambiguous wording -> clarify; unclear source -> run both and show both.
  Never pick one silently.
- An LLM's self-reported confidence is not a probability. Set thresholds on the dev set, or use
  agreement between the classifier and the LLM.

### The "both" route

"How many 2024 complaints concern issues covered by Reg Z's billing error rules?"

1. Docs step finds section 1026.13 and extracts what counts as a billing error.
2. A mapping step turns that into **values that exist in the database** (`issue`, `sub_issue`),
   as typed output checked against the real distinct values. A likely match is "Problem with a
   purchase shown on your statement" (14,595 card and checking complaints in 2024).
3. SQL step filters on those values.
4. The answer shows the mapping as an assumption: "I counted these issue categories as billing
   errors". This mapping is a judgment, so the user must be able to see and change it.

### SQL safety, in layers

| Layer | Stops |
|---|---|
| Separate login, `SELECT` on approved views only, no table access | Writes, reading app tables |
| Read-only transaction, `statement_timeout`, `work_mem`, connection limit | Runaway queries |
| Parser (`sqlglot`): one statement, `SELECT` only, allowlisted views, columns, functions | `pg_sleep`, `pg_read_file`, stacked statements, system catalogs |
| `EXPLAIN` cost limit | Expensive queries that a row limit would not stop |
| Row limit, with "truncated" shown to the user | Huge results, and answers from partial data |

The database role is the real boundary. The parser gives better errors and catches the rest.

### Silent-error defences

- **Semantic layer** (`metrics.yaml`): each metric's SQL, grain, allowed joins and caveats.
- **Join check:** reject joins not declared there; flag joins that multiply rows before a sum.
- **Value check:** a filter on a value that doesn't exist (`'credit card'` vs the real category)
  returns zero rows and looks like an answer. Look values up first.
- **Result checks:** empty result, all nulls, percentages outside 0-100, parts exceeding totals.
- **Second opinion, tested as an experiment:** generate SQL twice and compare results.
  Disagreement -> warn. Keep it only if it earns its cost.

### Document path

- Chunk by legal structure (section / paragraph / sub-paragraph) with the parent heading attached.
- Postgres full-text + `pgvector`, merged with reciprocal rank fusion, then a small reranker.
- Pull in definitions (1026.2, 1005.2) and cross-referenced sections.
- Index the metric and field definitions too, so "what does timely mean?" is answerable.

### Answer contract

`answer`, `claims[]` (each linked to a passage or a result cell), `sql`, `filters_in_words`,
`assumptions[]`, `passages[]`, `warnings[]`, `data_as_of`. Numbers in the prose are compared in
code with the result set, as DS_AGENT's claim checker does with metrics.

## Data

Checked against the live sources on 2026-12-26.

| Source | Use | What the check found |
|---|---|---|
| CFPB complaints (CC0) | fact table | 20.1M records. 2024: 2.73M, of which **87% are credit reporting**, mostly not about banks |
| FDIC institutions (API) | bank name, state, assets | 4,190 active banks; 135 parents own more than one; 669 list no parent. `ASSET` is in **thousands** of dollars |
| eCFR (API, XML) | Reg Z and Reg E text | About 590k and 125k words. **About 70% of each is the Official Interpretations**, so index them separately from the rule text |
| CFPB field reference | definitions | Keep in step with the schema |

**Load:** all products except credit reporting, 2023-2025, about 1.25M rows (245k, 369k, 633k).

Traps in that window, all worth a test question:

- **Category rename in 2023.** "Credit card or prepaid card" split into "Credit card" and
  "Prepaid card" during the year. Filtering on `'Credit card'` for 2023 returns 21,872 rows and
  misses 35,310 under the old name: a perfect silent error. Add a normalised product column.
- **2025 volume jumped** (all products: 2.7M to 5.4M). A trend answer needs that context.
- **Credit bureaus still appear** in card and checking complaints (TransUnion, Equifax and
  Experian are all in the 2024 top 10), so "top banks" must filter by company type.
- **Complaint narratives were not returned.** API records had no narrative field and the
  `has_narrative` filter had no effect. The bulk CSV was not opened. Don't plan on narratives.

**The name match is the hardest data task.** CFPB has `JPMORGAN CHASE & CO.`, FDIC has
`JPMORGAN CHASE&CO`; CFPB mixes parents (`WELLS FARGO & COMPANY`) with banks (`CITIBANK, N.A.`);
and Navy Federal (a credit union) and Chime (not a bank) have no FDIC row at all. Build a `company_bank_map` table by hand for about
the 50 largest companies, with a confidence column. Unmatched companies are reported as
unmatched, never dropped silently. One parent can own several banks: aggregate before joining.

Complaint counts are not failure rates; big banks get more complaints. "Worst bank" therefore
triggers a clarification, with complaints per $bn of assets offered as one option.

Views: `v_complaints`, `v_banks`, `v_company_bank`, `v_complaints_by_company_month`.
Injection tests use documents you write yourself (a fake internal policy with hidden
instructions), since the public data has no free text to attack through.

## Evaluation

| Set | Size | Use |
|---|---|---|
| Dev | 60, then 120 | Tuning |
| Held-out test | 60 | Run once per milestone, never tuned on |
| Security | 40 | Injection, write attempts, catalog reads, expensive queries |

Mix: 40% SQL, 25% docs, 15% both, 10% clarify, 10% refuse. Each item stores route, reference
SQL and result, required passages, and acceptable alternatives. Reference results are tied to
a **frozen data snapshot**, otherwise answers drift when data is refreshed.

| Part | Metrics |
|---|---|
| Router | accuracy per route, confusion matrix, confidently-wrong rate |
| SQL | result match, **silent error rate**, repair success |
| Docs | recall@5, MRR, citation accuracy |
| System | correct answers, refusal accuracy, P50/P95 latency, cost per question |
| Judge | agreement with your own labels (Cohen's kappa) on 50 answers |

With 60 test questions, one question is 1.7 points. Report confidence intervals and don't
claim small gains.

### Ablation table (README centrepiece)

| System | Correct | Silent errors | P95 | Cost |
|---|---|---|---|---|
| Docs only | | | | |
| SQL only | | | | |
| + router | | | | |
| + ordered "both" | | | | |
| + semantic layer | | | | |
| + value and join checks | | | | |
| + double generation | | | | |

## Phases

| # | Build | Done when |
|---|---|---|
| 0 | Repo, CI, Docker Compose, loaders, frozen snapshot, `company_bank_map` | One command loads everything; row counts and key uniqueness tested |
| 1 | 60 dev questions with reference answers; scoring harness | Harness scores a stub; you have checked every reference by hand |
| 2 | SQL path, naive first, then safety layers | Baseline silent error rate recorded; security set passes |
| 3 | Docs path: vector baseline, then hybrid, reranker | Recall@5 recorded for each step |
| 4 | Router (three versions), clarify, refuse | Best router chosen from numbers, not taste |
| 5 | Ordered "both" route; answer contract; number checking | Mixed questions beat the single-source baselines |
| 6 | Semantic layer, value/join/result checks, double generation | Ablation table filled; held-out test run |
| 7 | FastAPI + streaming, login, UI, tracing, caching, rate limits, model fallback | A stranger can use it and see SQL, passages and assumptions |
| 8 | Deploy, load test, CI score gate, README, demo video | Public URL; a deliberately bad prompt change fails CI |

**Smallest version worth showing:** phases 0-5. Do not start phase 7 before phase 6 has numbers.

CI gate: every PR runs unit and security tests plus a 20-question subset on cached model
replies; the full set runs on demand, to stay within free-tier limits.

## Stack

Python 3.11, uv, Postgres 16 + pgvector, sqlglot, LangGraph, LiteLLM (Groq main, Gemini
fallback, as in DS_AGENT), Sentence Transformers, FastAPI, Streamlit, Langfuse, pytest, ruff,
Docker, GitHub Actions.

```
bankquery/
  data/loaders/      cfpb.py fdic.py ecfr.py snapshot.py
  semantic/          metrics.yaml joins.yaml
  src/bankquery/     router/ sql/ docs/ graph.py answer.py verify.py llm.py api/ ui/
  evals/             questions/*.yaml harness.py judge.py reports/
  tests/             unit/ security/ integration/
```

Reuse from DS_AGENT: `llm.py` (fallbacks, budgets, call log), `config.py`, and the ideas in
`tools/claims.py` and `evaluation.py`.

## Risks

| Risk | Response |
|---|---|
| Name matching eats the schedule | Cap at 50 companies; report coverage |
| Free-tier rate limits slow evals | Don't run DS_AGENT evals at the same time (same Groq key); cache replies by prompt hash; small CI subset |
| Tuning to the dev set | Held-out set, run only at milestones |
| Database too large for free hosting | About 1.25M narrow rows; measure the size in phase 0 and drop to one year if needed |

## Interview questions this should let you answer

Why route instead of always doing both? How do you know a query is wrong if it runs? Why isn't a
row limit enough? What happens when the router is wrong? What did you try that didn't help?
