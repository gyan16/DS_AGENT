"""Command line: `dsagent run | profile | replay | datasets | mcp`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from dsagent.config import PROJECT_ROOT, AppConfig, Secrets, load_config
from dsagent.llm import LLMClient
from dsagent.run import execute_run, replay_run
from dsagent.tools.profiling import profile_dataset

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Autonomous data science agent for tabular ML.")
console = Console()

DEFAULT_GOAL = "Build the best validated model for the target, compared against baselines."
SEVERITY_STYLE = {"critical": "bold red", "warning": "yellow", "info": "dim"}


# ---- factories (tests replace these) -------------------------------------------------

def make_llm(cfg: AppConfig) -> LLMClient:
    return LLMClient(cfg.default, cfg.budgets)


def make_sandbox(cfg: AppConfig):
    from dsagent.sandbox.runner import SandboxRunner

    b = cfg.budgets
    sandbox = SandboxRunner(timeout_s=b.sandbox_timeout_seconds, memory=b.sandbox_memory,
                            cpus=b.sandbox_cpus)
    with console.status("Preparing the sandbox image (first time can take a few minutes)…"):
        sandbox.ensure_image()
    return sandbox


def make_reference(cfg: AppConfig):
    """AutoML reference baseline: builds its image once, then runs it with caching."""
    from dsagent import automl

    a = cfg.automl
    runner = automl.make_runner(memory=a.memory, cpus=a.cpus)
    with console.status("Preparing the AutoML image (first time can take several minutes)…"):
        runner.ensure_image()

    def reference(data_path, profile, metric, sha, extra_drops=()):
        with console.status(f"AutoML reference: AutoGluon, 5 folds × {a.time_limit_s}s…"):
            return automl.run_reference(data_path, profile, metric, runner, data_sha256=sha,
                                        cache_dir=PROJECT_ROOT / a.cache_dir,
                                        time_limit_s=a.time_limit_s, presets=a.presets,
                                        extra_drops=extra_drops)
    return reference


def make_mcp_tools(cfg: AppConfig, root: Path):
    """Start the data + sandbox MCP servers as subprocesses and connect to them."""
    from dsagent.mcp_servers.client import McpTools, stdio_servers

    make_sandbox(cfg)  # build the image here, not inside the server's first tool call
    b = cfg.budgets
    return McpTools(stdio_servers(root, timeout_s=b.sandbox_timeout_seconds,
                                  memory=b.sandbox_memory, cpus=b.sandbox_cpus))


# ---- helpers --------------------------------------------------------------------------

def _load_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(Path.cwd() / ".env")


def _check_keys(cfg: AppConfig) -> None:
    secrets = Secrets()
    needed = {"gemini/": secrets.gemini_api_key, "groq/": secrets.groq_api_key,
              "anthropic/": secrets.anthropic_api_key}
    missing = [m for m in cfg.default.chain
               for prefix, key in needed.items() if m.startswith(prefix) and not key]
    if missing:
        console.print(f"[yellow]No API key found for: {', '.join(missing)}. "
                      "Add it to .env (see .env.example).[/yellow]")


def _warnings_table(warnings: list[dict[str, Any]]) -> Table:
    t = Table("Severity", "Code", "Column", "Message", title="Data warnings")
    for w in sorted(warnings, key=lambda w: ["critical", "warning", "info"].index(w["severity"])):
        t.add_row(w["severity"], w["code"], str(w["column"] or "—"), w["message"],
                  style=SEVERITY_STYLE[w["severity"]])
    return t


def _metrics_table(m: dict[str, Any]) -> Table:
    t = Table("Model", "Mean", "Std",
              title=f"{m.get('metric')} ({m.get('cv_folds', '?')}-fold CV)")
    for name, s in m.get("models", {}).items():
        t.add_row(name + (" ⭐" if name == m.get("best_model") else ""),
                  f"{s['mean']:.4f}", f"{s['std']:.4f}")
    return t


def interactive_approver(question: dict[str, Any]) -> dict[str, Any]:
    console.rule(f"Plan for review (revision {question['revision']})")
    console.print(Syntax(json.dumps(question["plan"], indent=2), "json", word_wrap=True))
    if question.get("warnings"):
        console.print("[bold]Data warnings:[/bold] " + "; ".join(question["warnings"]))
    answer = typer.prompt("Approve? [y]es / [n]o / or type feedback to revise",
                          default="y").strip()
    if answer.lower() in {"y", "yes"}:
        return {"approved": True}
    if answer.lower() in {"n", "no"}:
        return {"approved": False}
    return {"approved": False, "feedback": answer}


# ---- commands -------------------------------------------------------------------------

@app.command()
def run(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV file"),
    target: str = typer.Option(..., "--target", "-t", help="Column to predict"),
    goal: str = typer.Option(DEFAULT_GOAL, "--goal", "-g"),
    auto_approve: bool = typer.Option(False, "--auto-approve",
                                      help="Skip the plan approval step"),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir"),
    max_retries: int | None = typer.Option(None, "--max-retries",
                                           help="Code fix attempts (default from config)"),
    critic_rounds: int | None = typer.Option(None, "--critic-rounds",
                                             help="Times the Critic may send work back "
                                                  "(default from config)"),
    tools: str = typer.Option("local", "--tools",
                              help="local: call tools in-process; mcp: through the MCP servers"),
    automl: bool = typer.Option(False, "--automl",
                                help="Also score an AutoGluon reference on the same folds "
                                     "(minutes; cached per dataset)"),
) -> None:
    """Run the agents on a CSV: profile → plan → (approve) → features → code → sandbox →
    critic → report."""
    if tools not in ("local", "mcp"):
        raise typer.BadParameter("--tools must be 'local' or 'mcp'")
    _load_env()
    cfg = load_config()
    _check_keys(cfg)
    kwargs: dict[str, Any] = {
        "data_path": data, "target": target, "goal": goal, "llm": make_llm(cfg),
        "runs_dir": runs_dir, "approver": None if auto_approve else interactive_approver,
        "max_code_retries": (max_retries if max_retries is not None
                             else cfg.budgets.max_code_retries),
        "max_critic_rounds": (critic_rounds if critic_rounds is not None
                              else cfg.budgets.max_critic_rounds),
        "routes": cfg.roles, "tools": tools,
        "reference": make_reference(cfg) if automl else None,
    }
    if tools == "mcp":
        with make_mcp_tools(cfg, data.resolve().parent) as mcp_tools:
            outcome = execute_run(sandbox=mcp_tools, profiler=mcp_tools.profile, **kwargs)
    else:
        outcome = execute_run(sandbox=make_sandbox(cfg), **kwargs)
    state = outcome.state
    from dsagent.tracking import safe_log_run

    mlflow_id = safe_log_run(outcome.run_dir, cfg.tracking)
    style = "green" if outcome.status == "done" else "red"
    console.print(Panel(f"Status: [{style}]{outcome.status}[/{style}]\n"
                        f"Run folder: {outcome.run_dir}\n"
                        f"Report: {outcome.run_dir / 'report.md'}"
                        + (f"\nMLflow run: {mlflow_id} (experiment {cfg.tracking.experiment!r})"
                           if mlflow_id else ""), title="dsagent run"))
    if state.get("metrics"):
        console.print(_metrics_table(state["metrics"]))
    for review in state.get("critic_reviews", []):
        verified = [i for i in review["issues"] if i["verified"]]
        console.print(f"Critic round {review['round']}: [bold]{review['decision']}[/bold] "
                      f"({len(verified)} verified issue(s))")
        for i in verified:
            console.print(f"  [{i['severity']}] {i['problem']}")
    if state.get("summary"):
        console.print(Panel(state["summary"], title="Summary"))
    rec = json.loads((outcome.run_dir / "run.json").read_text())
    for name, c in ((rec.get("significance") or {}).get("comparisons") or {}).items():
        console.print(f"Paired test {name.replace('_vs_', ' vs ')}: gain {c['mean_diff']:+.4f}, "
                      f"p = {c['p_value']:.4f} ({'significant' if c['significant'] else 'not significant'})")
    vs = rec.get("vs_automl")
    if vs and vs.get("comparable"):
        console.print(f"AutoML reference: {vs['automl_score']:.4f} vs agent "
                      f"{vs['agent_score']:.4f} (gap {vs['gap']:+.4f}, positive = AutoML better)")
    elif (rec.get("automl") or {}).get("error"):
        console.print("[yellow]AutoML reference failed; see report.md[/yellow]")
    for c in state.get("report_checks", []):
        console.print(f"[yellow]Unverified claim ({c['code']}): {c['message']}[/yellow]")
    if state.get("error"):
        console.print(f"[red]{state['error'][-1500:]}[/red]")
    raise typer.Exit(0 if outcome.status == "done" else 1)


@app.command()
def profile(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV file"),
    target: str = typer.Option(..., "--target", "-t"),
    as_json: bool = typer.Option(False, "--json", help="Print the full profile as JSON"),
) -> None:
    """Profile a dataset (no LLM): task type, column kinds, leakage and quality warnings."""
    prof = profile_dataset(pd.read_csv(data), target)
    if as_json:
        typer.echo(json.dumps(prof, indent=1))
        return
    ti = prof["target_info"]
    console.print(f"[bold]{data.name}[/bold]: {prof['n_rows']} rows × {prof['n_cols']} columns, "
                  f"task = [cyan]{ti['task_type']}[/cyan]"
                  + (f", imbalance ratio {ti['imbalance_ratio']}" if "imbalance_ratio" in ti else ""))
    if prof["warnings"]:
        console.print(_warnings_table(prof["warnings"]))
    else:
        console.print("[green]No data warnings.[/green]")
    top = list(prof["single_feature_scores"].items())[:5]
    console.print("Strongest single features: "
                  + ", ".join(f"{c} ({s:.3f})" for c, s in top))


@app.command(name="automl")
def automl_cmd(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV file"),
    target: str = typer.Option(..., "--target", "-t"),
    metric: str | None = typer.Option(None, "--metric",
                                      help="e.g. roc_auc, pr_auc, r2, rmse (default: by task)"),
) -> None:
    """Score the AutoGluon reference baseline alone (no LLM), with the agent's CV setup."""
    from dsagent.run import sha256_file

    cfg = load_config()
    prof = profile_dataset(pd.read_csv(data), target)
    res = make_reference(cfg)(data.resolve(), prof, metric, sha256_file(data))
    if res.get("error"):
        console.print(f"[red]{res['error']}[/red]")
        raise typer.Exit(1)
    console.print(f"AutoGluon ({res['config']['presets']}, {res['config']['time_limit']}s per "
                  f"fold): {res['metric']} = {res['mean']:.4f} ± {res['std']:.4f} over "
                  f"{res['cv_folds']} folds" + (" [dim](cached)[/dim]" if res.get("cached") else ""))
    console.print("Fold scores: " + ", ".join(f"{x:.4f}" for x in res["fold_scores"]))


@app.command(name="eval")
def eval_cmd(
    data: Path = typer.Argument(..., exists=True, dir_okay=False, help="CSV file"),
    target: str = typer.Option(..., "--target", "-t"),
    n_runs: int = typer.Option(3, "--runs", "-n", help="How many agent runs to score"),
    goal: str = typer.Option(DEFAULT_GOAL, "--goal", "-g"),
    automl: bool = typer.Option(False, "--automl", help="Score the gap to AutoGluon too"),
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir"),
) -> None:
    """Run the agent N times (auto-approved) and score it: planted traps caught, score, gap
    to AutoML, unverified claims, attempts, tokens."""
    from dsagent.evaluation import evaluate
    from dsagent.tracking import safe_log_run

    _load_env()
    cfg = load_config()
    _check_keys(cfg)
    sandbox = make_sandbox(cfg)
    reference = make_reference(cfg) if automl else None
    if reference:
        from dsagent.datasets import traps_for

        # the reference must not score on planted leaks the agent is expected to drop
        trap_cols = sorted(traps_for(data))
        base_reference = reference

        def reference(data_path, profile, metric, sha):
            return base_reference(data_path, profile, metric, sha, extra_drops=trap_cols)

    def run_once(run_id: str):
        with console.status(f"Agent run {run_id}…"):
            out = execute_run(data_path=data, target=target, goal=goal, llm=make_llm(cfg),
                              sandbox=sandbox, runs_dir=runs_dir, run_id=run_id,
                              max_code_retries=cfg.budgets.max_code_retries,
                              max_critic_rounds=cfg.budgets.max_critic_rounds,
                              routes=cfg.roles, reference=reference)
        safe_log_run(out.run_dir, cfg.tracking)
        return out

    def on_run(i: int, s: dict[str, Any]) -> None:
        traps = f", traps {s['traps_caught']}/{s['traps_judged']}" if "traps_caught" in s else ""
        score = "—" if s["score"] is None else f"{s['score']:.4f}"
        console.print(f"Run {i}/{n_runs}: {s['status']}, {s['best_model']} {score}{traps}, "
                      f"{s['code_attempts']} attempt(s), {s['llm_tokens']} tokens")

    result = evaluate(data, target, n_runs, run_once, out_dir=runs_dir / "evals", on_run=on_run)
    a = result["aggregate"]
    for col, t in (a.get("traps") or {}).items():
        console.print(f"Trap {col} ({t['kind']}): caught {t['caught']}/{t['judged']} "
                      f"[{', '.join(t['outcomes'])}]")
    console.print(Panel(f"Evaluation {result['eval_id']}: {a['done']}/{a['runs']} runs "
                        f"finished\nReport: {runs_dir / 'evals' / (result['eval_id'] + '.md')}",
                        title="dsagent eval"))


@app.command()
def runs(
    runs_dir: Path = typer.Option(Path("runs"), "--runs-dir"),
    track: bool = typer.Option(False, "--track",
                               help="Log every run folder to MLflow (skips ones already logged)"),
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """List past runs side by side: scores, significance, AutoML gap, cost."""
    from dsagent.tracking import load_records, log_run

    records = load_records(runs_dir)
    t = Table("Run", "Data", "Status", "Best", "Score", "Lift vs linear", "p (vs linear)",
              "AutoML gap", "Attempts", "Tokens", title=f"Runs in {runs_dir}")
    for r in records[:limit]:
        m = r.get("metrics") or {}
        best = m.get("best_model")
        score = (m.get("models") or {}).get(best, {}).get("mean")
        lift = (r.get("lift_over_baselines") or {}).get("vs_linear")
        comps = (r.get("significance") or {}).get("comparisons") or {}
        p = next((c["p_value"] for k, c in comps.items() if k.endswith("_vs_linear")), None)
        gap = (r.get("vs_automl") or {}).get("gap")
        fmt = lambda x, f: "—" if x is None else format(x, f)
        t.add_row(r["run_id"], Path(r["inputs"]["data_path"]).stem, str(r.get("status")),
                  str(best or "—"), fmt(score, ".4f"), fmt(lift, "+.4f"), fmt(p, ".3f"),
                  fmt(gap, "+.4f"), str(len(r.get("attempts") or [])),
                  str((r.get("llm") or {}).get("total_tokens", "—")))
    console.print(t)
    if track:
        cfg = load_config()
        if not cfg.tracking.mlflow_uri:
            raise typer.BadParameter("tracking.mlflow_uri is empty in config/models.yaml")
        for r in records:
            log_run(Path(r["_dir"]), cfg.tracking)
        console.print(f"Logged {len(records)} run(s) to MLflow ({cfg.tracking.mlflow_uri}, "
                      f"experiment {cfg.tracking.experiment!r}). Browse with: "
                      f"mlflow ui --backend-store-uri {cfg.tracking.mlflow_uri}")


@app.command()
def replay(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="runs/<run_id>"),
    data: Path | None = typer.Option(None, "--data", help="Data file if it moved"),
) -> None:
    """Re-run a finished run's final code on the same data and check the metrics match."""
    _load_env()
    result = replay_run(run_dir, make_sandbox(load_config()), data_path=data)
    ok = result["data_matches"] and result["metrics_match"]
    for label, value in (("Data unchanged (sha256)", result["data_matches"]),
                         ("Code ran", result["execution_ok"]),
                         ("Metrics identical", result["metrics_match"])):
        console.print(f"{'✅' if value else '❌'} {label}")
    if result["stderr_tail"]:
        console.print(f"[red]{result['stderr_tail']}[/red]")
    raise typer.Exit(0 if ok else 1)


@app.command()
def datasets(
    download: bool = typer.Option(False, "--download", help="Download missing datasets"),
    force: bool = typer.Option(False, "--force", help="Re-download even if present"),
    traps: bool = typer.Option(False, "--traps",
                               help="Also build adult-traps: adult plus planted trap columns"),
) -> None:
    """List the development datasets (OpenML) and optionally download them to data/."""
    from dsagent import datasets as ds

    if traps:
        with console.status("Building adult-traps…"):
            path = ds.make_traps("adult")
        console.print(f"Built {path} with traps: " + ", ".join(
            f"{c} ({t.kind}, caught by {t.caught_by})" for c, t in ds.TRAPS.items()))

    t = Table("Name", "OpenML id", "Target", "Task", "Status", "Why it's useful",
              title="Development datasets")
    for name, spec in ds.DATASETS.items():
        if download:
            with console.status(f"Downloading {name} from OpenML…"):
                ds.download(name, force=force)
        path = ds.csv_path(name)
        status = "[green]downloaded[/green]" if path.exists() else "[dim]missing[/dim]"
        t.add_row(name, str(spec.openml_id), spec.target, spec.task, status, spec.why)
    console.print(t)
    if not download:
        console.print("Run [bold]dsagent datasets --download[/bold] to fetch missing ones.")


@app.command()
def ui(
    port: int = typer.Option(8501, "--port"),
    host: str = typer.Option("localhost", "--host",
                             help="localhost keeps the UI on this machine"),
) -> None:
    """Open the web UI: start runs, approve plans, inspect and compare results."""
    import subprocess
    import sys

    app_path = Path(__file__).parent / "ui" / "app.py"
    raise typer.Exit(subprocess.call([
        sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port),
        "--server.address", host, "--browser.gatherUsageStats", "false"]))


@app.command()
def mcp(
    server: str = typer.Argument(..., help="data | sandbox"),
    root: Path = typer.Option(Path.cwd(), "--root",
                              help="Only files under this directory can be read or mounted"),
) -> None:
    """Serve the agent's tools as an MCP server on stdio (for Claude Code, IDEs, ...)."""
    from dsagent.mcp_servers.__main__ import serve

    if server not in ("data", "sandbox"):
        raise typer.BadParameter("server must be 'data' or 'sandbox'")
    b = load_config().budgets
    serve(server, root, timeout_s=b.sandbox_timeout_seconds, memory=b.sandbox_memory,
          cpus=b.sandbox_cpus)


if __name__ == "__main__":
    app()
