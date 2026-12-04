"""VerdictIQ CLI: run, eval, generate, show-trace, raw-loop."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import REPO_ROOT, get_settings
from .llm import LLMUnavailable, make_llm
from .models import Verdict
from .trace import Tracer, load_trace, rich_printer, trace_table

if str(REPO_ROOT) not in sys.path:  # evals/ and data/ live at the repo root
    sys.path.insert(0, str(REPO_ROOT))

app = typer.Typer(add_completion=False, help="Extraction reads your documents. VerdictIQ decides if they're right.")
console = Console()

LLM_OPT = typer.Option(None, "--llm", help="subapi (default, real model via SubAPI) or mock (deterministic, offline)")
VERDICT_STYLE = {Verdict.PASS: "green", Verdict.PASS_EXPLAINED: "green", Verdict.MISMATCH: "red",
                 Verdict.NEEDS_REVIEW: "yellow", Verdict.CANNOT_CHECK: "yellow"}


def _llm(mode: Optional[str]):
    settings = get_settings(mode)
    llm = make_llm(settings)
    if hasattr(llm, "ping"):
        llm.ping()
    return settings, llm


def _case_dir(pack: str, case: str) -> Path:
    from .adapters.facts_json import list_cases
    for d in list_cases(pack):
        if d.name == case:
            return d
    p = Path(case)
    if p.is_dir():
        return p
    console.print(f"[red]Case '{case}' not found for pack {pack}. Run `verdictiq generate` first.[/red]")
    raise typer.Exit(2)


def _fail_unreachable(exc: LLMUnavailable) -> None:
    console.print(f"[bold red]{exc}[/bold red]")
    console.print("[dim]Tip: add --llm mock to run offline with the deterministic fake model.[/dim]")
    raise typer.Exit(3)


@app.command()
def run(pack: str = typer.Option("freight_ratecard", "--pack"), case: str = typer.Option(..., "--case"),
        llm: Optional[str] = LLM_OPT) -> None:
    """Check one case and stream the trace live, ending with the verdict panel."""
    from .graph import run_case
    from .models import Verdict
    from .rules.engine import load_pack_by_id
    try:
        settings, client = _llm(llm)
    except LLMUnavailable as exc:
        _fail_unreachable(exc)
    case_dir = _case_dir(pack, case)
    tracer = Tracer(on_event=rich_printer(console))
    console.rule(f"VerdictIQ · {case} · pack {pack} · llm {client.name}" + (f" ({settings.model})" if client.name != "mock" else ""))
    try:
        state = run_case(case_dir, load_pack_by_id(pack), client, tracer)
    except LLMUnavailable as exc:
        _fail_unreachable(exc)
    v: Verdict = state["verdict"]
    body = Table.grid(padding=(0, 2))
    body.add_row("[bold]Verdict[/bold]", f"[bold {VERDICT_STYLE[v]}]{v.value}[/bold {VERDICT_STYLE[v]}]")
    body.add_row("Failed rules", ", ".join(state.get("failed_rules", [])) or "none")
    if state.get("overcharge"):
        body.add_row("Overcharge", f"{state['overcharge']:.2f} {state['bundle'].invoice.currency}")
    ev = state.get("evidence", [])
    for e in ev[:8]:
        where = " · ".join(x for x in (e.doc_id, e.clause, f"line {e.line_id}" if e.line_id else None) if x)
        body.add_row("Evidence", f"[dim]{where}[/dim]  {e.text}")
    for r in [r for r in state.get("rule_results", []) if r.status == "fail"][:6]:
        body.add_row("Calculation", f"{r.rule_id}: {r.calculation}")
    for inv in state.get("investigations", []):
        body.add_row("Investigation", f"{inv.rule_id}/{inv.line_id} → {inv.resolution} "
                     f"({len(inv.steps)} steps: {', '.join(s.action for s in inv.steps)})")
    body.add_row("Explanation", f"{state.get('explanation', '')} [dim]({state.get('explanation_source')})[/dim]")
    body.add_row("Totals", f"{tracer.llm_calls} LLM calls · {tracer.tokens_in}+{tracer.tokens_out} tokens · "
                 f"{tracer.elapsed_ms:.0f} ms · est. ${tracer.cost_usd:.4f} (API-equivalent)")
    body.add_row("Trace", str(tracer.path.relative_to(REPO_ROOT)) if tracer.path else "-")
    console.print(Panel(body, title=f"{case} → {v.value}", border_style=VERDICT_STYLE[v]))


@app.command("eval")
def eval_cmd(pack: str = typer.Option("freight_ratecard", "--pack"), llm: Optional[str] = LLM_OPT,
             case: Optional[list[str]] = typer.Option(None, "--case", help="limit to these case ids")) -> None:
    """Run all cases, compare with expected.json, print metrics and write evals/reports/."""
    from evals.run_evals import run_evals
    try:
        report = run_evals(pack, llm, cases=case, console=console)
    except LLMUnavailable as exc:
        _fail_unreachable(exc)
    s = report["summary"]
    raise typer.Exit(0 if s["errors"] == 0 else 1)


@app.command()
def generate(pack: str = typer.Option("freight_ratecard", "--pack"), seed: int = typer.Option(42, "--seed")) -> None:
    """(Re)generate the synthetic cases with a fixed seed."""
    from data.generator import generate as gen
    paths = gen(pack_id=pack, seed=seed)
    console.print(f"Generated {len(paths)} cases for {pack} (seed {seed}).")


@app.command("show-trace")
def show_trace(path: Path) -> None:
    """Pretty-print a trace JSONL file."""
    events = load_trace(path)
    console.print(trace_table(events))
    end = next((e for e in reversed(events) if e.kind == "run_end"), None)
    if end:
        console.print(f"Total: {end.meta.get('total_tokens', 0)} tokens · {end.latency_ms:.0f} ms · "
                      f"est. ${end.meta.get('total_cost_usd', 0):.4f} · verdict {end.name}")


@app.command("raw-loop")
def raw_loop(case: str = typer.Option(..., "--case"), pack: str = typer.Option("freight_ratecard", "--pack"),
             line: Optional[str] = typer.Option(None, "--line"), llm: Optional[str] = LLM_OPT) -> None:
    """Hand-written agent loop with no framework (for comparison)."""
    from .raw_loop import run_raw_loop
    try:
        _, client = _llm(llm)
        tracer = Tracer(run_id=None, on_event=rich_printer(console))
        out = run_raw_loop(_case_dir(pack, case), client, tracer, line)
    except LLMUnavailable as exc:
        _fail_unreachable(exc)
    console.print(Panel(f"line {out['line_id']} → [bold]{out['verdict']}[/bold] after {out['steps']} tool calls · "
                        f"{tracer.tokens} tokens · {tracer.elapsed_ms:.0f} ms", title=f"raw loop · {case}"))


if __name__ == "__main__":
    app()
