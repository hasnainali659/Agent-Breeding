"""CLI commands for evolution — run epochs, check status."""

from __future__ import annotations

import asyncio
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
def run_evolution(
    epochs: int = typer.Option(1, "--epochs", "-n", help="Number of epochs to run"),
    suite: str = typer.Option("quick", "--suite", "-s", help="Evaluation task suite"),
    offspring: int = typer.Option(5, "--offspring", "-o", help="Offspring per epoch"),
    selection: str = typer.Option("tournament", "--selection", help="Selection method"),
    mutation: float = typer.Option(0.15, "--mutation", "-m", help="Base mutation rate"),
    domain: str = typer.Option("", "--domain", "-d", help="Restrict to domain"),
) -> None:
    """Run one or more evolution epochs."""
    from agentbreeding.evolution.epoch import EpochConfig, EpochManager

    Database.connect()

    config = EpochConfig(
        offspring_per_epoch=offspring,
        selection_method=selection,
        task_suite=suite,
        base_mutation_rate=mutation,
    )

    manager = EpochManager()
    console.print(f"[bold]Running {epochs} evolution epoch(s)...[/bold]\n")

    try:
        results = _run_async(manager.run_epochs(epochs, config, domain=domain))
    except Exception as e:
        console.print(f"[red]Evolution failed:[/red] {e}")
        raise typer.Exit(1)

    # Display results for each epoch
    for result in results:
        _display_epoch_result(result)

    # Summary
    if len(results) > 1:
        first_avg = results[0].avg_fitness
        last_avg = results[-1].avg_fitness
        delta = last_avg - first_avg
        trend = "[green]improved[/green]" if delta > 0 else ("[red]declined[/red]" if delta < 0 else "[yellow]unchanged[/yellow]")

        console.print(Panel(
            f"[bold]Evolution Summary[/bold]\n\n"
            f"  Epochs:         {len(results)}\n"
            f"  Initial avg:    {first_avg:.3f}\n"
            f"  Final avg:      {last_avg:.3f}\n"
            f"  Trend:          {trend} ({delta:+.3f})\n"
            f"  Best fitness:   {results[-1].best_fitness:.3f}\n"
            f"  Total bred:     {sum(r.offspring_bred for r in results)}",
            border_style="blue",
        ))


@app.command("status")
def evolution_status(
    domain: str = typer.Option("", "--domain", "-d", help="Filter by domain"),
) -> None:
    """Show current population status and evolution readiness."""
    from agentbreeding.evolution.population import PopulationManager

    Database.connect()
    pop = PopulationManager()

    stats = _run_async(pop.get_stats(domain=domain))

    console.print(Panel(
        f"[bold]Population Status[/bold]\n\n"
        f"  Active:        {stats.active}\n"
        f"  Archived:      {stats.archived}\n"
        f"  Retired:       {stats.retired}\n"
        f"  Total:         {stats.total}\n"
        f"  Avg fitness:   {stats.avg_fitness:.3f}\n"
        f"  Best fitness:  {stats.best_fitness:.3f}\n"
        f"  Best agent:    {stats.best_agent_id[:20] if stats.best_agent_id else 'N/A'}\n"
        f"  Avg generation: G{stats.avg_generation:.1f}\n\n"
        f"  Ready for evolution: {'[green]Yes[/green]' if stats.active >= 2 else '[red]No (need 2+ active agents with fitness scores)[/red]'}",
        border_style="cyan",
    ))


def _display_epoch_result(result) -> None:  # type: ignore[no-untyped-def]
    """Display a single epoch result."""
    console.print(Panel(
        f"  Offspring bred:  {result.offspring_bred}\n"
        f"  Promoted:        {len(result.promoted)}\n"
        f"  Archived:        {len(result.archived)}\n"
        f"  Retired:         {len(result.retired)}\n"
        f"  Best fitness:    {result.best_fitness:.3f}\n"
        f"  Avg fitness:     {result.avg_fitness:.3f}\n"
        f"  Diversity:       {result.diversity_score:.3f}\n"
        f"  Mutation rate:   {result.mutation_rate_used:.3f}"
        + (f"\n  Diversity inject: {result.diversity_injected}" if result.diversity_injected else ""),
        title=f"Epoch {result.epoch_number}",
        border_style="green",
    ))
