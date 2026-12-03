# Decision log

Every tool, API and architecture choice is recorded here after we discuss it.
Format: date · decision · why · alternatives considered · status.

| # | Date | Decision | Why | Alternatives | Status |
|---|------|----------|-----|--------------|--------|
| 1 | 2026-12-03 | Scope: tabular ML on messy business data; output is a validated model + audit trail | A project whose conclusions you can trust stands out; "CSV → charts" is too common | NLP / vision / time series (later) | ✅ Agreed |
| 2 | 2026-12-03 | Language: **Python** | The whole ML stack (pandas, sklearn, LangGraph, AutoGluon) is Python | TypeScript | ✅ Agreed |
| 3 | 2026-12-03 | Orchestration: **LangGraph from the start** | Checkpointing, `interrupt()` for human approval, graph grows from 1 agent to 6 | Plain loop first; Claude Agent SDK; CrewAI | ✅ Agreed |
| 4 | 2026-12-03 | Sandbox: **Docker** (`--network none`, CPU/mem/pids/time limits) | Free; the most impressive piece | E2B (hosted, paid after credits); gVisor (can be added as Docker runtime later) | ✅ Agreed |
| 5 | 2026-12-03 | LLMs: **free APIs during development**, choose a paid API before deployment | Keep API spend at $0 while building | Claude from day one | ✅ Agreed |
| 6 | 2026-12-03 | Free provider: **Gemini (Google AI Studio) primary, Groq fallback**, all calls via **LiteLLM** | Strongest free tool-calling; switching to paid later is one config line | OpenRouter `:free` | ✅ Agreed |
| 7 | 2026-12-03 | **No Ollama** for agent reasoning | RTX 3050 has 4 GB VRAM: only ~3–4B models fit, and they are unreliable at tool calling; 7–8B models spill into RAM and get slow. Tests use LiteLLM mock responses instead, so they use no quota | Ollama with a 3B model for tests | ✅ Agreed |
| 8 | 2026-12-03 | Package manager: **uv** | Fast, lockfile for reproducibility | pip + venv, Poetry | ✅ Agreed |
| 9 | 2026-12-03 | Week 1–2 tools are plain Python functions behind one interface; wrapped as **MCP servers in weeks 3–4** | Get the loop working first; MCP adds a process boundary that's easier to add once tools are stable | MCP from day one | ✅ Agreed |
| 10 | 2026-12-03 | Sandbox image pins the same library versions as the host env; installs `libgomp1` (needed by LightGBM). Optional build secret `extra_ca` for building behind a TLS proxy (cloud dev box only; ignored on a laptop) | Reproducibility; one Dockerfile for every machine | Full `python:3.12` base (no apt, but ~1 GB bigger) | ✅ Done |
| 11 | 2026-12-03 | **Rule-based result checks** after every execution (baselines present, metric fits task + direction, true best model, CV used, no target / ID / leakage-flagged / plan-excluded features). Errors send the code back like a crash | Cheap, exact, deterministic: the first layer of the Critic; the LLM Critic (weeks 3–4) adds judgment on top instead of re-checking basics | Leave everything to the LLM Critic | ✅ Done |
| 12 | 2026-12-03 | Datasets via **scikit-learn `fetch_openml`** (HTTPS to openml.org only), one folder per dataset; dev set = `credit-g` (31), `adult` (1590), `diamonds` (42225). Cloud env allows `openml.org`, `www.openml.org`, `api.openml.org` | Already a dependency; HTTPS only. The `openml` package fetches parquet from a MinIO server over plain HTTP, which is fragile behind proxies | `openml` package (removed 2026-12-03) | ✅ Done |
| 13 | 2026-12-03 | Profiler tuned on real data: imbalance warning at **3:1** (was 10:1); new `REDUNDANT_COLUMNS` (one-to-one or \|corr\| ≥ 0.999) and `IMPOSSIBLE_VALUES` (rare, isolated zeros/negatives) | Profiling adult/diamonds showed accuracy wasn't flagged at 3.2:1, `education`/`education-num` duplicate each other, and 20 diamonds rows have a 0 dimension | Leave thresholds; rely on the LLM to notice | ✅ Done |
| 14 | 2026-12-03 | Primary model for now: **Groq `openai/gpt-oss-120b`**, fallback Groq `qwen/qwen3.8-27b`, Gemini last | The Gemini key was rejected (`AQ.` key type, then `API_KEY_INVALID`); `llama-3.3-70b-versatile` is not available on the Groq key. First real run on `adult`: 5 LLM calls, 17k tokens, 3 code attempts, done | Wait for a working Gemini key | ✅ Done (revisit when Gemini key works) |
