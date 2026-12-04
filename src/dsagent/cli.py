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
    }
    if tools == "mcp":
        with make_mcp_tools(cfg, data.resolve().parent) as mcp_tools:
            outcome = execute_run(sandbox=mcp_tools, profiler=mcp_tools.profile, **kwargs)
    else:
        outcome = execute_run(sandbox=make_sandbox(cfg), **kwargs)
    state = outcome.state
    style = "green" if outcome.status == "done" else "red"
    console.print(Panel(f"Status: [{style}]{outcome.status}[/{style}]\n"
                        f"Run folder: {outcome.run_dir}\n"
                        f"Report: {outcome.run_dir / 'report.md'}", title="dsagent run"))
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
) -> None:
    """List the development datasets (OpenML) and optionally download them to data/."""
    from dsagent import datasets as ds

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
