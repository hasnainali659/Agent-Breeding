"""CLI commands for evaluation — run, compare, leaderboard."""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentbreeding.core.database import Database

app = typer.Typer(no_args_is_help=True)
console = Console()


def _run_async(coro):  # type: ignore[no-untyped-def]
    return asyncio.get_event_loop().run_until_complete(coro)


@app.command("run")
def run_eval(
    agents: list[str] = typer.Option(["all"], "--agents", "-a", help="Agent IDs to evaluate (or 'all')"),
    suite: str = typer.Option("quick", "--suite", "-s", help="Task suite: all, quick, sales_standard, etc."),
) -> None:
    """Run evaluation suite on one or more agents."""
    from agentbreeding.core.registry import AgentRegistry
    from agentbreeding.evaluation.arena import EvalArena

    Database.connect()
    registry = AgentRegistry()
    arena = EvalArena(registry=registry)

    # Resolve agent IDs
    if not agents or agents == ["all"]:
        all_agents = _run_async(registry.list(status="active"))
        agent_ids = [a.identity.agent_id for a in all_agents]
    else:
        agent_ids = agents

    if not agent_ids:
        console.print("[yellow]No agents found to evaluate.[/yellow]")
        return

    console.print(f"[bold]Evaluating {len(agent_ids)} agent(s) on suite '{suite}'...[/bold]\n")

    try:
        run = _run_async(arena.evaluate(agent_ids, task_suite=suite))
    except Exception as e:
        console.print(f"[red]Evaluation failed:[/red] {e}")
        raise typer.Exit(1)

    # Display results
    if not run.fitness_scores:
        console.print("[yellow]No results generated.[/yellow]")
        return

    table = Table(title=f"Evaluation Results — {run.task_suite} ({run.task_count} tasks)", show_lines=True)
    table.add_column("Rank", justify="center", width=4)
    table.add_column("Agent", style="bold")
    table.add_column("Fitness", justify="right", style="green")
    table.add_column("Quality", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Efficiency", justify="right")
    table.add_column("Tasks", justify="center")
    table.add_column("Cost", justify="right", style="dim")

    sorted_scores = sorted(run.fitness_scores, key=lambda f: f.overall, reverse=True)
    for rank, fs in enumerate(sorted_scores, 1):
        table.add_row(
            str(rank),
            fs.agent_id[:20],
            f"{fs.overall:.3f}",
            f"{fs.breakdown.quality:.3f}",
            f"{fs.breakdown.accuracy:.3f}",
            f"{fs.breakdown.efficiency:.3f}",
            str(fs.tasks_completed),
            f"${fs.total_cost_usd:.4f}",
        )

    console.print(table)
    console.print(f"\n[dim]Run ID: {run.run_id} | Total: ${run.total_cost_usd:.4f} | {run.total_tokens:,} tokens[/dim]")


@app.command("compare")
def compare(
    agent_a: str = typer.Argument(help="First agent ID"),
    agent_b: str = typer.Argument(help="Second agent ID"),
    suite: str = typer.Option("quick", "--suite", "-s", help="Task suite to use"),
) -> None:
    """Head-to-head comparison of two agents."""
    from agentbreeding.core.registry import AgentRegistry
    from agentbreeding.evaluation.arena import EvalArena

    Database.connect()
    registry = AgentRegistry()
    arena = EvalArena(registry=registry)

    console.print(f"[bold]Comparing agents head-to-head...[/bold]\n")

    try:
        result = _run_async(arena.compare(agent_a, agent_b, task_suite=suite))
    except Exception as e:
        console.print(f"[red]Comparison failed:[/red] {e}")
        raise typer.Exit(1)

    # Summary
    winner_label = "A" if result["overall_winner"] == agent_a else "B"
    console.print(Panel(
        f"[bold]Agent A:[/bold] {agent_a[:20]} — Fitness: {result['fitness_a']:.3f}\n"
        f"[bold]Agent B:[/bold] {agent_b[:20]} — Fitness: {result['fitness_b']:.3f}\n\n"
        f"[bold green]Winner: Agent {winner_label}[/bold green] | "
        f"Wins: A={result['wins_a']}, B={result['wins_b']}, Ties={result['ties']}",
        title="Head-to-Head Comparison",
        border_style="blue",
    ))

    # Per-task breakdown
    if result["task_comparisons"]:
        table = Table(title="Per-Task Results", show_lines=True)
        table.add_column("Task", style="dim")
        table.add_column("Agent A", justify="right")
        table.add_column("Agent B", justify="right")
        table.add_column("Winner", justify="center")
        table.add_column("Delta", justify="right")

        for tc in result["task_comparisons"]:
            winner_str = "A" if tc["winner"] == agent_a else ("B" if tc["winner"] == agent_b else "Tie")
            delta_str = f"{tc['delta']:+.1f}" if tc["delta"] != 0 else "0.0"
            winner_style = "[green]" if winner_str == "A" else ("[red]" if winner_str == "B" else "[dim]")

            table.add_row(
                tc["task_id"][:30],
                f"{tc['agent_a_score']:.1f}",
                f"{tc['agent_b_score']:.1f}",
                f"{winner_style}{winner_str}[/]",
                delta_str,
            )

        console.print(table)


@app.command("leaderboard")
def leaderboard(
    domain: str = typer.Option("", "--domain", "-d", help="Filter by domain"),
    limit: int = typer.Option(20, "--limit", "-n", help="Number of entries"),
) -> None:
    """Show agent rankings by fitness score."""
    from agentbreeding.evaluation.leaderboard import Leaderboard

    Database.connect()
    lb = Leaderboard()

    entries = _run_async(lb.get_rankings(domain=domain, limit=limit))

    if not entries:
        console.print("[dim]No ranked agents found. Run an evaluation first:[/dim]")
        console.print("  agentbreeding eval run --agents all --suite quick")
        return

    title = "Leaderboard"
    if domain:
        title += f" — {domain}"

    table = Table(title=title, show_lines=True)
    table.add_column("#", justify="center", width=3)
    table.add_column("Agent", style="bold")
    table.add_column("Domain", style="cyan")
    table.add_column("Gen", justify="center")
    table.add_column("Fitness", justify="right", style="green")
    table.add_column("Quality", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Efficiency", justify="right")

    for entry in entries:
        fitness_style = "green" if entry.fitness_score >= 0.7 else ("yellow" if entry.fitness_score >= 0.4 else "red")
        table.add_row(
            str(entry.rank),
            entry.agent_name,
            entry.domain,
            f"G{entry.generation}",
            f"[{fitness_style}]{entry.fitness_score:.3f}[/]",
            f"{entry.quality:.3f}" if entry.quality else "—",
            f"{entry.accuracy:.3f}" if entry.accuracy else "—",
            f"{entry.efficiency:.3f}" if entry.efficiency else "—",
        )

    console.print(table)
