"""dsagent UI (weeks 7-8): start a run, approve its plan, watch it work, inspect the results.

Start with `dsagent ui` (or `streamlit run src/dsagent/ui/app.py`). Pages:

- New run    pick a development dataset or upload a CSV, check the data (no LLM), start
             the agents; the run pauses for YOUR plan approval (approve / reject / revise
             with feedback) unless you turn approval off
- Runs       every run in runs/: scores, paired test, AutoML gap, Critic, report, the
             code of every attempt with its output, the supervisor's routing, every LLM call
- Compare    runs side by side, and `dsagent eval` results

Runs execute in background threads (ui/jobs.py); the page polls them every 2 seconds.
Environment: DSAGENT_DATA_DIR / DSAGENT_RUNS_DIR override data/ and runs/.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from dsagent.config import PROJECT_ROOT
from dsagent.tracking import load_records
from dsagent.ui.jobs import Job, JobRegistry

DATA_DIR = Path(os.environ.get("DSAGENT_DATA_DIR", PROJECT_ROOT / "data"))
RUNS_DIR = Path(os.environ.get("DSAGENT_RUNS_DIR", PROJECT_ROOT / "runs"))
DEFAULT_GOAL = "Build the best validated model for the target, compared against baselines."

# data-viz palette (validated reference instance): categorical slots in fixed order
SERIES = ["#257de0", "#f47230", "#00b894"]
MODEL_COLORS = {"dummy": SERIES[1], "linear": SERIES[2], "lightgbm": SERIES[0]}
INK, INK_2 = "#191919", "#666666"

st.set_page_config(page_title="dsagent", page_icon="🔎", layout="wide")


# ----------------------------------------------------------------------------- plumbing

@st.cache_resource
def registry() -> JobRegistry:
    return JobRegistry()


@st.cache_resource
def _sandbox():
    from dsagent.cli import make_sandbox
    from dsagent.config import load_config

    return make_sandbox(load_config())


def real_run(*, data_path: Path, target: str, goal: str, automl: bool,
             critic_rounds: int, **kw: Any):
    """One agent run with the project's real LLM, sandbox, AutoML and tracking."""
    from dsagent.cli import _load_env, make_llm, make_reference
    from dsagent.config import load_config
    from dsagent.run import execute_run
    from dsagent.tracking import safe_log_run

    _load_env()
    cfg = load_config()
    out = execute_run(data_path=data_path, target=target, goal=goal, llm=make_llm(cfg),
                      sandbox=_sandbox(), runs_dir=RUNS_DIR,
                      max_code_retries=cfg.budgets.max_code_retries,
                      max_critic_rounds=critic_rounds, routes=cfg.roles,
                      reference=make_reference(cfg) if automl else None, **kw)
    safe_log_run(out.run_dir, cfg.tracking)
    return out


def run_fn():
    # tests put a fake runner in the session; the app uses the real one
    return st.session_state.get("_run_fn") or real_run


def datasets() -> dict[str, Path]:
    """name -> CSV for every dataset folder (data/<name>/<name>.csv and uploads)."""
    found = {}
    for csv in sorted(DATA_DIR.glob("*/*.csv")) + sorted(DATA_DIR.glob("uploads/*/*.csv")):
        name = csv.stem if csv.parent.parent == DATA_DIR else f"upload: {csv.stem}"
        found[name] = csv
    return found


def default_target(csv: Path) -> str | None:
    meta = csv.parent / "meta.json"
    return json.loads(meta.read_text()).get("target") if meta.exists() else None


def save_upload(upload) -> Path:
    """Each upload gets its own folder: the sandbox mounts a dataset's folder read-only."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(upload.name).stem).strip("-") or "upload"
    folder = DATA_DIR / "uploads" / stem
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.csv"
    path.write_bytes(upload.getvalue())
    return path


def _fmt(x: Any, f: str) -> str:
    return "—" if x is None else format(x, f)


# ----------------------------------------------------------------------------- charts

def _base(chart: alt.Chart) -> alt.Chart:
    return chart.configure_axis(labelColor=INK_2, titleColor=INK_2, gridColor="#ececec",
                                domainColor="#d0d0d0", tickColor="#d0d0d0") \
        .configure_view(strokeWidth=0)


def importance_chart(fi: dict[str, float]) -> alt.Chart:
    rows = sorted(((k, abs(v)) for k, v in fi.items()), key=lambda kv: -kv[1])[:15]
    total = sum(v for _, v in rows) or 1.0
    df = pd.DataFrame([{"feature": k, "share": v / total} for k, v in rows])
    return _base(alt.Chart(df).mark_bar(color=SERIES[0], cornerRadiusEnd=4, height=14).encode(
        x=alt.X("share:Q", title="Share of importance", axis=alt.Axis(format="%")),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("share:Q", format=".1%")],
    ).properties(height=26 * len(df)))


def folds_chart(models: dict[str, Any], metric: str) -> alt.Chart | None:
    rows = [{"model": name, "fold": i + 1, "score": s}
            for name, m in models.items() if isinstance(m, dict)
            for i, s in enumerate(m.get("fold_scores") or [])]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    names = list(dict.fromkeys(df["model"]))
    colors = [MODEL_COLORS.get(n, SERIES[i % 3]) for i, n in enumerate(names)]
    lo, hi = df["score"].min(), df["score"].max()
    pad = (hi - lo) * 0.1 or 0.01
    enc = {"x": alt.X("fold:O", title="CV fold", axis=alt.Axis(labelAngle=0)),
           "y": alt.Y("score:Q", title=metric, scale=alt.Scale(domain=[lo - pad, hi + pad])),
           "color": alt.Color("model:N", scale=alt.Scale(domain=names, range=colors),
                              legend=alt.Legend(orient="top", title=None)),
           "tooltip": ["model:N", "fold:O", alt.Tooltip("score:Q", format=".4f")]}
    lines = alt.Chart(df).mark_line(strokeWidth=2).encode(**enc)
    points = alt.Chart(df).mark_point(size=70, filled=True, stroke="white",
                                      strokeWidth=2).encode(**enc)
    return _base((lines + points).properties(height=260))


def compare_chart(df: pd.DataFrame) -> alt.Chart:
    bars = alt.Chart(df).mark_bar(color=SERIES[0], cornerRadiusEnd=4, height=16).encode(
        x=alt.X("score:Q", title="Best CV score", scale=alt.Scale(zero=False)),
        y=alt.Y("run:N", title=None, sort=None),
        tooltip=["run:N", "best:N", alt.Tooltip("score:Q", format=".4f"),
                 alt.Tooltip("automl:Q", format=".4f", title="AutoML")])
    ticks = alt.Chart(df.dropna(subset=["automl"])).mark_tick(
        color=INK, thickness=2, size=22).encode(
        x="automl:Q", y=alt.Y("run:N", sort=None),
        tooltip=["run:N", alt.Tooltip("automl:Q", format=".4f", title="AutoML")])
    return _base((bars + ticks).properties(height=34 * len(df) + 20))


# ----------------------------------------------------------------------------- run view

_STEP_NUMBER = re.compile(r"^[0-9]+[.)]\s*")


def plan_view(plan: dict[str, Any]) -> None:
    if "raw_plan" in plan:
        st.markdown(plan["raw_plan"])
        return
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Task**  \n{plan.get('task_type', '—')}")
    c2.markdown(f"**Metric**  \n{plan.get('metric', '—')}"
                + (f" (also {', '.join(plan['secondary_metrics'])})"
                   if plan.get("secondary_metrics") else ""))
    c3.markdown(f"**Excluded columns**  \n{', '.join(plan.get('exclude_columns') or []) or 'none'}")
    st.markdown(f"**Validation:** {plan.get('validation', '—')}")
    if plan.get("steps"):
        steps = [_STEP_NUMBER.sub("", str(s)) for s in plan["steps"]]
        st.markdown("**Steps**\n" + "\n".join(f"1. {s}" for s in steps))
    if plan.get("risks"):
        st.markdown("**Risks**\n" + "\n".join(f"- {r}" for r in plan["risks"]))


def run_view(run_dir: Path) -> None:
    rec = json.loads((run_dir / "run.json").read_text())
    m = rec.get("metrics") or {}
    models = m.get("models") or {}
    best = m.get("best_model")
    status = rec.get("status")
    st.subheader(f"Run {rec['run_id']}")
    st.caption(f"{Path(rec['inputs']['data_path']).name} · target `{rec['inputs']['target']}` · "
               f"status **{status}** · tools {rec.get('tools')}")
    if rec.get("error"):
        st.error(rec["error"][-1500:])

    comps = (rec.get("significance") or {}).get("comparisons") or {}
    vs_lin = next((c for k, c in comps.items() if k.endswith("_vs_linear")), None)
    vs = rec.get("vs_automl") or {}
    c = st.columns(4)
    c[0].metric(f"Best: {best or '—'}", _fmt((models.get(best) or {}).get("mean"), ".4f"),
                help=f"{m.get('metric')}, {m.get('cv_folds')}-fold CV")
    c[1].metric("Lift over linear", _fmt((rec.get("lift_over_baselines") or {})
                                         .get("vs_linear"), "+.4f"))
    c[2].metric("Paired test vs linear",
                "—" if not vs_lin else ("significant" if vs_lin["significant"]
                                        else "not significant"),
                help=None if not vs_lin else f"p = {vs_lin['p_value']}")
    c[3].metric("Gap to AutoML", _fmt(vs.get("gap") if vs.get("comparable") else None, "+.4f"),
                help="positive = AutoML better")

    tabs = st.tabs(["Summary", "Models", "Critic", "Plan & features", "Code", "Trace",
                    "LLM calls", "Report"])
    state_summary = None
    report_md = (run_dir / "report.md").read_text() if (run_dir / "report.md").exists() else ""
    if "## Summary" in report_md:
        state_summary = report_md.split("## Summary", 1)[1].split("\n## ", 1)[0].strip()
    with tabs[0]:
        st.markdown(state_summary or "_No summary (the run did not finish)._")
        for chk in rec.get("report_checks") or []:
            st.warning(f"Claim the checker could not verify ({chk['code']}): {chk['message']}")
        if (rec.get("automl") or {}).get("error"):
            st.warning("The AutoML reference could not be computed.")
        for chk in rec.get("checks") or []:
            st.info(f"{chk['code']}: {chk['message']}")
    with tabs[1]:
        if models:
            rows = [{"model": n + (" ⭐" if n == best else ""), "CV mean": s.get("mean"),
                     "std": s.get("std"), "train": s.get("train_mean"),
                     **{k: v for k, v in (s.get("secondary") or {}).items()}}
                    for n, s in models.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            ch = folds_chart(models, str(m.get("metric")))
            if ch is not None:
                st.markdown("**Score on each CV fold** (the paired test compares these)")
                st.altair_chart(ch, width="stretch")
            if comps:
                st.dataframe(pd.DataFrame([{"comparison": k.replace("_vs_", " vs "), **v}
                                           for k, v in comps.items()]),
                             hide_index=True, width="stretch")
                st.caption(rec["significance"]["test"])
            if vs.get("comparable"):
                st.markdown(f"**AutoML reference:** {vs['automl_score']:.4f} ± "
                            f"{vs['automl_std']:.4f} vs agent {vs['agent_score']:.4f} "
                            f"(gap {vs['gap']:+.4f})")
            if isinstance(m.get("feature_importance"), dict) and m["feature_importance"]:
                st.markdown(f"**What drives {best}'s predictions**")
                st.altair_chart(importance_chart(m["feature_importance"]), width="stretch")
        else:
            st.info("No accepted results.")
    with tabs[2]:
        reviews = rec.get("critic_reviews") or []
        if not reviews:
            st.info("The Critic did not review this run.")
        for r in reviews:
            st.markdown(f"**Round {r['round']}** (attempt {r['attempt']}): **{r['decision']}**")
            for i in r["issues"]:
                mark = "✅ verified" if i["verified"] else "❌ evidence not found, discarded"
                with st.expander(f"[{i['severity']}/{i['category']}] {i['problem'][:110]}"):
                    st.markdown(f"{i['problem']}\n\n**Evidence** ({mark}): `{i['evidence']}`"
                                f"\n\n**Fix:** {i['fix']}")
    with tabs[3]:
        if rec.get("plan"):
            plan_view(rec["plan"])
        for a in rec.get("approvals") or []:
            st.caption(f"Plan revision {a['revision']}: "
                       f"{'approved' if a['approved'] else 'rejected'}"
                       + (f" — “{a['feedback']}”" if a.get("feedback") else ""))
        spec = rec.get("feature_spec")
        if spec:
            st.markdown("**Feature spec**")
            st.markdown("Used: " + ", ".join(f"`{c}`" for c in spec["use_columns"]))
            st.dataframe(pd.DataFrame(spec["drop"]), hide_index=True, width="stretch")
            for e in spec.get("enforced", []):
                st.caption(f"Enforced in code: {e}")
    with tabs[4]:
        attempts = rec.get("attempts") or []
        if attempts:
            labels = [f"Attempt {a['attempt']} (round {a['round']}): "
                      f"{'ok' if a['ok'] else 'failed'}" for a in attempts]
            pick = st.selectbox("Script", range(len(attempts)), format_func=lambda i: labels[i],
                                index=len(attempts) - 1)
            a = attempts[pick]
            code_file = run_dir / "code" / f"attempt_{a['attempt']}.py"
            if code_file.exists():
                st.code(code_file.read_text(), language="python")
            if a.get("problem"):
                st.error(a["problem"])
            if a.get("stdout_tail"):
                st.markdown("**Printed output**")
                st.code(a["stdout_tail"], language=None)
            if a.get("stderr_tail"):
                with st.expander("Error output"):
                    st.code(a["stderr_tail"], language=None)
    with tabs[5]:
        for i, t in enumerate(rec.get("routing") or [], 1):
            st.markdown(f"{i}. **{t['to']}**: {t['reason']}")
    with tabs[6]:
        log = run_dir / "llm_log.jsonl"
        calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        detail = (rec.get("llm") or {}).get("calls_detail") or []
        st.caption(f"{len(calls)} call(s), {(rec.get('llm') or {}).get('total_tokens')} tokens")
        for call, d in zip(calls, detail + [{}] * len(calls), strict=False):
            title = (f"#{call['call']} {call['role']} · {call['model']} · "
                     f"{d.get('prompt_tokens', '?')}+{d.get('completion_tokens', '?')} tokens"
                     + (" · ⚠ cut off" if call.get("finish_reason") == "length" else ""))
            with st.expander(title):
                for msg in call["messages"]:
                    st.markdown(f"**{msg['role']}**")
                    st.code(str(msg["content"])[:6000], language=None)
                st.markdown("**reply**")
                st.code(call["reply"][:8000], language=None)
    with tabs[7]:
        st.download_button("Download report.md", report_md, file_name=f"{rec['run_id']}.md")
        st.markdown(report_md)


# ----------------------------------------------------------------------------- pages

def page_new_run() -> None:
    st.title("New run")
    reg = registry()
    choices = datasets()
    source = st.radio("Data", ["Development dataset", "Upload a CSV"], horizontal=True)
    csv: Path | None = None
    if source == "Upload a CSV":
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            csv = save_upload(up)
            st.caption(f"Saved to {csv.relative_to(DATA_DIR.parent) if DATA_DIR.parent in csv.parents else csv}")
    elif choices:
        name = st.selectbox("Dataset", list(choices))
        csv = choices[name]
    else:
        st.info("No datasets yet: run `dsagent datasets --download`, or upload a CSV.")
    if csv is None:
        return

    columns = list(pd.read_csv(csv, nrows=5).columns)
    guess = default_target(csv)
    target = st.selectbox("Target column", columns,
                          index=columns.index(guess) if guess in columns else len(columns) - 1)
    with st.expander("Check the data first (no LLM, a few seconds)"):
        if st.button("Profile"):
            from dsagent.tools.profiling import profile_dataset

            prof = profile_dataset(pd.read_csv(csv), target)
            ti = prof["target_info"]
            st.markdown(f"{prof['n_rows']:,} rows × {prof['n_cols']} columns · task "
                        f"**{ti['task_type']}**"
                        + (f" · imbalance {ti['imbalance_ratio']}" if "imbalance_ratio" in ti
                           else ""))
            if prof["warnings"]:
                st.dataframe(pd.DataFrame(prof["warnings"]), hide_index=True, width="stretch")
            else:
                st.success("No data warnings.")

    goal = st.text_area("Goal", DEFAULT_GOAL, height=70)
    c1, c2, c3 = st.columns(3)
    approve = c1.toggle("I approve the plan", value=True,
                        help="The run pauses after planning until you approve, reject or "
                             "send feedback")
    automl = c2.toggle("AutoML reference", value=False,
                       help="Also score AutoGluon on the same folds (adds minutes; cached)")
    rounds = c3.number_input("Critic revision rounds", 0, 5, 2)
    if st.button("Start run", type="primary"):
        job = reg.start(run_fn(), {"data_path": csv, "target": target, "goal": goal,
                                   "automl": automl, "critic_rounds": int(rounds)},
                        approve=approve)
        st.session_state["current"] = job.run_id

    # this session's run, else any run still going (a waiting plan must never be lost
    # because the tab that started it was closed)
    current = st.session_state.get("current")
    if current not in reg.jobs:
        active = reg.active()
        current = active[-1].run_id if active else None
    if current:
        st.divider()
        live_job(reg.jobs[current])


@st.fragment(run_every=2)
def live_job(job: Job) -> None:
    icon = {"waiting": "⏸️", "finished": "✅", "crashed": "💥"}.get(job.status, "⏳")
    st.markdown(f"### {icon} Run {job.run_id}: {job.status}")
    if job.question:
        q = job.question
        st.warning(f"The planner's plan (revision {q['revision']}) is waiting for your decision.")
        plan_view(q["plan"])
        if q.get("warnings"):
            st.caption("Data warnings: " + "; ".join(q["warnings"]))
        feedback = st.text_input("Feedback for a revised plan (optional)",
                                 key=f"fb-{job.run_id}-{q['revision']}")
        b1, b2, b3 = st.columns(3)
        if b1.button("Approve", type="primary", key=f"ok-{job.run_id}-{q['revision']}"):
            job.answer(True)
            st.rerun(scope="fragment")
        if b2.button("Revise with feedback", disabled=not feedback.strip(),
                     key=f"rev-{job.run_id}-{q['revision']}"):
            job.answer(False, feedback)
            st.rerun(scope="fragment")
        if b3.button("Reject", key=f"no-{job.run_id}-{q['revision']}"):
            job.answer(False)
            st.rerun(scope="fragment")
    with st.expander("Progress", expanded=not job.done):
        for e in job.events[-60:]:
            st.markdown(f"`{e['t']:>6.1f}s` {e['text']}")
    if job.status == "crashed":
        st.error(job.error)
    if job.outcome is not None:
        run_view(job.outcome.run_dir)


def page_runs() -> None:
    st.title("Runs")
    records = load_records(RUNS_DIR)
    if not records:
        st.info(f"No runs in {RUNS_DIR} yet.")
        return
    rows = []
    for r in records:
        m = r.get("metrics") or {}
        best = m.get("best_model")
        comps = (r.get("significance") or {}).get("comparisons") or {}
        p = next((c["p_value"] for k, c in comps.items() if k.endswith("_vs_linear")), None)
        rows.append({"run": r["run_id"], "data": Path(r["inputs"]["data_path"]).stem,
                     "status": r.get("status"), "best": best,
                     "score": (m.get("models") or {}).get(best, {}).get("mean"),
                     "metric": m.get("metric"),
                     "lift vs linear": (r.get("lift_over_baselines") or {}).get("vs_linear"),
                     "p vs linear": p,
                     "AutoML gap": (r.get("vs_automl") or {}).get("gap"),
                     "attempts": len(r.get("attempts") or []),
                     "tokens": (r.get("llm") or {}).get("total_tokens")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    pick = st.selectbox("Open a run", [r["run_id"] for r in records])
    run_view(RUNS_DIR / pick)


def page_compare() -> None:
    st.title("Compare")
    records = [r for r in load_records(RUNS_DIR) if r.get("metrics")]
    if records:
        ids = st.multiselect("Runs", [r["run_id"] for r in records],
                             default=[r["run_id"] for r in records[:6]])
        chosen = [r for r in records if r["run_id"] in ids]
        if chosen:
            df = pd.DataFrame([{
                "run": r["run_id"], "data": Path(r["inputs"]["data_path"]).stem,
                "best": r["metrics"].get("best_model"), "metric": r["metrics"].get("metric"),
                "score": r["metrics"]["models"].get(r["metrics"].get("best_model"), {})
                .get("mean"),
                "automl": (r.get("vs_automl") or {}).get("automl_score"),
                "unverified claims": len(r.get("report_checks") or []),
                "attempts": len(r.get("attempts") or []),
                "tokens": (r.get("llm") or {}).get("total_tokens")} for r in chosen])
            metrics = df["metric"].dropna().unique()
            if len(metrics) == 1:
                st.markdown(f"**Best {metrics[0]} per run**; the dark tick is the AutoML "
                            "reference where one was scored")
                st.altair_chart(compare_chart(df), width="stretch")
            else:
                st.caption("The runs use different metrics, so scores are not charted together.")
            st.dataframe(df, hide_index=True, width="stretch")
    st.subheader("Evaluations (`dsagent eval`)")
    evals = sorted((RUNS_DIR / "evals").glob("*.md"), reverse=True)
    if not evals:
        st.caption("No evaluations yet: `dsagent eval data/adult-traps/adult-traps.csv "
                   "--target class --runs 3`")
    for f in evals[:10]:
        with st.expander(f.stem):
            st.markdown(f.read_text())


@st.fragment(run_every=3)
def active_jobs() -> None:
    """Sidebar list of live jobs; refreshes itself so finished runs drop off."""
    for j in registry().active():
        st.caption(f"{'⏸️ waiting for you' if j.status == 'waiting' else '⏳ running'}: "
                   f"{j.run_id}")


def main() -> None:
    reg = registry()
    waiting = [j for j in reg.active() if j.status == "waiting"]
    with st.sidebar:
        st.markdown("**dsagent**: a data science agent you can audit")
        active_jobs()
    if waiting:
        st.toast(f"{len(waiting)} run(s) waiting for plan approval on New run")
    pages = {"new": page_new_run, "runs": page_runs, "compare": page_compare}
    if st.session_state.get("_page") in pages:  # tests open a page directly
        pages[st.session_state["_page"]]()
        return
    nav = st.navigation([st.Page(page_new_run, title="New run", icon="▶️", default=True),
                         st.Page(page_runs, title="Runs", icon="📋", url_path="runs"),
                         st.Page(page_compare, title="Compare", icon="📊", url_path="compare")])
    nav.run()


main()
