"""CLI commands for breeding — crossover, mutate, fuse, lineage."""

from __future__ import annotations

import asyncio
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentbreeding.core.database import Database
from agentbreeding.core.lineage_tracker import LineageTracker

app = typer.Typer(no_args_is_help=True)
console = Console()


def _run_async(coro):  # type: ignore[no-untyped-def]
    return asyncio.get_event_loop().run_until_complete(coro)


def _get_engine():  # type: ignore[no-untyped-def]
    from agentbreeding.breeding.engine import BreedingEngine
    Database.connect()
    return BreedingEngine()


@app.command("crossover")
def crossover(
    parent_a: str = typer.Argument(help="Parent A agent ID"),
    parent_b: str = typer.Argument(help="Parent B agent ID"),
    strategy: str = typer.Option("dominant", "--strategy", "-s", help="uniform | dominant | selective"),
    dominance: float = typer.Option(0.6, "--dominance", "-d", help="Dominance weight (0.5-0.95)"),
    mutation_rate: float = typer.Option(0.15, "--mutation-rate", "-m", help="Mutation probability (0.0-1.0)"),
    seed: int = typer.Option(0, "--seed", help="Random seed for reproducibility"),
) -> None:
    """Breed two agents via crossover (standard breeding)."""
    from agentbreeding.models.breeding import BreedingStrategy, CrossoverConfig

    config = CrossoverConfig(
        parent_a_id=parent_a,
        parent_b_id=parent_b,
        strategy=BreedingStrategy(strategy),
        dominant_parent=parent_a,
        dominance_weight=dominance,
        mutation_rate=mutation_rate,
        mutation_seed=seed,
    )

    try:
        engine = _get_engine()
        offspring, result = _run_async(engine.crossover(config))
        _display_breeding_result(offspring, result)
    except Exception as e:
        console.print(f"[red]Breeding failed:[/red] {e}")
        raise typer.Exit(1)


@app.command("mutate")
def mutate(
    parent: str = typer.Argument(help="Parent agent ID"),
    rate: float = typer.Option(0.15, "--rate", "-r", help="Mutation rate (0.0-1.0)"),
    seed: int = typer.Option(0, "--seed", help="Random seed"),
) -> None:
    """Create a mutant variant of a single agent."""
    from agentbreeding.models.breeding import MutationConfig

    config = MutationConfig(
        parent_id=parent,
        mutation_rate=rate,
        mutation_seed=seed,
    )

    try:
        engine = _get_engine()
        offspring, result = _run_async(engine.mutate(config))
        _display_breeding_result(offspring, result)
    except Exception as e:
        console.print(f"[red]Mutation failed:[/red] {e}")
        raise typer.Exit(1)


@app.command("fuse")
def fuse(
    parents: list[str] = typer.Argument(help="Parent agent IDs (3-6)"),
    weights: str = typer.Option("", "--weights", "-w", help="Comma-separated weights (must sum to 1.0)"),
    mutation_rate: float = typer.Option(0.10, "--mutation-rate", "-m", help="Mutation probability"),
    seed: int = typer.Option(0, "--seed", help="Random seed"),
) -> None:
    """Fuse 3+ agents into one super-agent."""
    from agentbreeding.models.breeding import FusionConfig

    if len(parents) < 3:
        console.print("[red]Fusion requires at least 3 parents.[/red]")
        raise typer.Exit(1)

    # Parse weights
    if weights:
        weight_list = [float(w.strip()) for w in weights.split(",")]
    else:
        # Equal weights
        weight_list = [1.0 / len(parents)] * len(parents)

    config = FusionConfig(
        parent_ids=parents,
        weights=weight_list,
        mutation_rate=mutation_rate,
        mutation_seed=seed,
    )

    try:
        engine = _get_engine()
        offspring, result = _run_async(engine.fuse(config))
        _display_breeding_result(offspring, result)
    except Exception as e:
        console.print(f"[red]Fusion failed:[/red] {e}")
        raise typer.Exit(1)


@app.command("lineage")
def lineage(
    agent_id: str = typer.Argument(help="Agent ID to show lineage for"),
) -> None:
    """Show the family tree / lineage of an agent."""
    Database.connect()
    tracker = LineageTracker()

    try:
        tree = _run_async(tracker.build_tree(agent_id))
    except Exception as e:
        console.print(f"[red]Error building lineage:[/red] {e}")
        raise typer.Exit(1)

    if not tree.nodes:
        console.print("[dim]No lineage data found for this agent.[/dim]")
        return

    ascii_tree = tree.to_ascii()
    console.print(Panel(
        ascii_tree,
        title=f"Family Tree — {tree.total_agents} agent(s), max G{tree.max_generation}",
        border_style="blue",
    ))


# ─── Helpers ──────────────────────────────────────────────────────────


def _display_breeding_result(offspring, result) -> None:  # type: ignore[no-untyped-def]
    """Display breeding result in a nice panel."""
    mutations_str = ""
    if result.mutations_applied:
        mutations_str = "\n\n[bold]Mutations Applied:[/bold]"
        for m in result.mutations_applied:
            mutations_str += f"\n  • {m.type.value}: {m.detail or 'N/A'}"

    conflicts_str = ""
    if result.conflicts_detected:
        conflicts_str = "\n\n[yellow]Conflicts Detected:[/yellow]"
        for c in result.conflicts_detected:
            conflicts_str += f"\n  ⚠ {c}"

    console.print(Panel(
        f"[bold green]Breeding successful![/bold green]\n\n"
        f"  Offspring: {offspring.identity.avatar} [bold]{offspring.identity.name}[/bold]\n"
        f"  ID:        {offspring.identity.agent_id}\n"
        f"  Method:    {result.method}\n"
        f"  Strategy:  {result.strategy or 'N/A'}\n"
        f"  Gen:       G{result.generation}\n"
        f"  Parents:   {', '.join(result.parent_ids)}\n"
        f"  Domain:    {offspring.identity.domain.value}\n"
        f"  Model:     {offspring.llm.primary_model}\n"
        f"  Primary:   {', '.join(offspring.capabilities.primary[:5])}"
        f"{'...' if len(offspring.capabilities.primary) > 5 else ''}"
        f"{mutations_str}{conflicts_str}",
        title="Breeding Result",
        border_style="green",
    ))
