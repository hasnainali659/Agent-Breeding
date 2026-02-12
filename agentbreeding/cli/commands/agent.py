"""CLI commands for agent management — create, list, show, chat, delete, export."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agentbreeding.core.database import Database
from agentbreeding.core.registry import AgentNotFoundError, AgentRegistry
from agentbreeding.core.runtime import AgentRuntime, AgentSession
from agentbreeding.models.genome import AgentGenome
from agentbreeding.utils.yaml_loader import genome_to_yaml, load_genome_yaml

app = typer.Typer(no_args_is_help=True)
console = Console()


def _run_async(coro):  # type: ignore[no-untyped-def]
    """Run an async function from sync CLI context."""
    return asyncio.get_event_loop().run_until_complete(coro)


def _get_registry() -> AgentRegistry:
    """Get a registry instance, ensuring DB connection."""
    Database.connect()
    return AgentRegistry()


def _find_template(name: str) -> Path | None:
    """Find a template YAML file by name (e.g., 'sales/closer')."""
    templates_dir = Path(__file__).parent.parent.parent.parent / "templates"

    # Try exact match
    for suffix in [".yaml", ".yml"]:
        path = templates_dir / f"{name}{suffix}"
        if path.exists():
            return path

    # Try with domain subdirectory
    if "/" in name:
        for suffix in [".yaml", ".yml"]:
            path = templates_dir / f"{name}{suffix}"
            if path.exists():
                return path

    return None


def _list_templates() -> list[str]:
    """List all available template names."""
    templates_dir = Path(__file__).parent.parent.parent.parent / "templates"
    templates: list[str] = []
    if templates_dir.exists():
        for domain_dir in sorted(templates_dir.iterdir()):
            if domain_dir.is_dir():
                for yaml_file in sorted(domain_dir.glob("*.yaml")):
                    templates.append(f"{domain_dir.name}/{yaml_file.stem}")
                for yaml_file in sorted(domain_dir.glob("*.yml")):
                    templates.append(f"{domain_dir.name}/{yaml_file.stem}")
    return templates


# ─── Commands ──────────────────────────────────────────────────────────


@app.command("create")
def create(
    genome: str = typer.Option("", "--genome", "-g", help="Path to a genome YAML file"),
    template: str = typer.Option("", "--template", "-t", help="Template name (e.g., 'sales/closer')"),
) -> None:
    """Create a new agent from a genome YAML file or template."""
    if not genome and not template:
        console.print("[red]Error:[/red] Provide either --genome or --template")
        console.print("\nAvailable templates:")
        for t in _list_templates():
            console.print(f"  {t}")
        raise typer.Exit(1)

    if genome:
        path = Path(genome)
        if not path.exists():
            console.print(f"[red]Error:[/red] File not found: {genome}")
            raise typer.Exit(1)
    elif template:
        path = _find_template(template)
        if not path:
            console.print(f"[red]Error:[/red] Template not found: {template}")
            console.print("\nAvailable templates:")
            for t in _list_templates():
                console.print(f"  {t}")
            raise typer.Exit(1)
    else:
        raise typer.Exit(1)

    try:
        registry = _get_registry()
        agent = _run_async(registry.create_from_yaml(path))
        console.print(Panel(
            f"[bold green]Agent created successfully![/bold green]\n\n"
            f"  ID:     {agent.identity.agent_id}\n"
            f"  Name:   {agent.identity.avatar} {agent.identity.name}\n"
            f"  Domain: {agent.identity.domain.value}\n"
            f"  Model:  {agent.llm.primary_model}\n"
            f"  Gen:    G{agent.versioning.generation}",
            title="New Agent",
            border_style="green",
        ))
    except Exception as e:
        console.print(f"[red]Error creating agent:[/red] {e}")
        raise typer.Exit(1)


@app.command("list")
def list_agents(
    domain: str = typer.Option("", "--domain", "-d", help="Filter by domain"),
    status: str = typer.Option("", "--status", "-s", help="Filter by status"),
) -> None:
    """List all agents."""
    registry = _get_registry()
    agents = _run_async(registry.list(domain=domain, status=status))

    if not agents:
        console.print("[dim]No agents found. Create one with:[/dim]")
        console.print("  agentbreeding agent create --template sales/closer")
        return

    table = Table(title="Agents", show_lines=True)
    table.add_column("ID", style="dim")
    table.add_column("Name", style="bold")
    table.add_column("Domain", style="cyan")
    table.add_column("Gen", justify="center")
    table.add_column("Model", style="dim")
    table.add_column("Status", justify="center")
    table.add_column("Fitness", justify="right")

    for agent in agents:
        status_style = {
            "active": "[green]active[/green]",
            "archived": "[yellow]archived[/yellow]",
            "retired": "[red]retired[/red]",
            "draft": "[dim]draft[/dim]",
        }.get(agent.status.value, agent.status.value)

        fitness = f"{agent.fitness_score:.2f}" if agent.fitness_score else "—"

        table.add_row(
            agent.identity.agent_id,
            f"{agent.identity.avatar} {agent.identity.name}",
            agent.identity.domain.value,
            f"G{agent.versioning.generation}",
            agent.llm.primary_model.split("/")[-1][:20],
            status_style,
            fitness,
        )

    console.print(table)
    console.print(f"\n[dim]Total: {len(agents)} agent(s)[/dim]")


@app.command("show")
def show(
    agent_id: str = typer.Argument(help="Agent ID (or first few characters)"),
) -> None:
    """Show detailed information about an agent."""
    registry = _get_registry()

    try:
        agent = _run_async(registry.get(agent_id))
    except AgentNotFoundError:
        # Try partial ID match
        agents = _run_async(registry.list())
        matches = [a for a in agents if a.identity.agent_id.startswith(agent_id)]
        if len(matches) == 1:
            agent = matches[0]
        elif len(matches) > 1:
            console.print(f"[yellow]Multiple matches for '{agent_id}':[/yellow]")
            for a in matches:
                console.print(f"  {a.identity.agent_id}  {a.identity.name}")
            return
        else:
            console.print(f"[red]Agent not found:[/red] {agent_id}")
            raise typer.Exit(1)

    # Display genome details
    console.print(Panel(
        _format_agent_details(agent),
        title=f"{agent.identity.avatar} {agent.identity.name}",
        border_style="blue",
    ))


@app.command("chat")
def chat(
    agent_id: str = typer.Argument(help="Agent ID to chat with"),
) -> None:
    """Start an interactive chat session with an agent."""
    registry = _get_registry()

    try:
        agent = _run_async(registry.get(agent_id))
    except AgentNotFoundError:
        # Try partial match
        agents = _run_async(registry.list())
        matches = [a for a in agents if a.identity.agent_id.startswith(agent_id)]
        if len(matches) == 1:
            agent = matches[0]
        else:
            console.print(f"[red]Agent not found:[/red] {agent_id}")
            raise typer.Exit(1)

    console.print(Panel(
        f"Chatting with [bold]{agent.identity.avatar} {agent.identity.name}[/bold]\n"
        f"Domain: {agent.identity.domain.value} | Model: {agent.llm.primary_model}\n"
        f"Type [bold cyan]/quit[/bold cyan] to exit, [bold cyan]/stats[/bold cyan] for session stats.",
        border_style="green",
    ))

    runtime = AgentRuntime()
    session = runtime.get_session(agent)

    while True:
        try:
            user_input = console.input("[bold cyan]You:[/bold cyan] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input.strip():
            continue

        if user_input.strip().lower() == "/quit":
            stats = session.get_stats()
            console.print(f"\n[dim]Session: {stats['messages']} messages, "
                         f"{stats['total_tokens']} tokens, ${stats['total_cost_usd']:.4f}[/dim]")
            break

        if user_input.strip().lower() == "/stats":
            stats = session.get_stats()
            console.print(Panel(
                f"Messages: {stats['messages']}\n"
                f"Tokens:   {stats['total_tokens']}\n"
                f"Cost:     ${stats['total_cost_usd']:.4f}",
                title="Session Stats",
                border_style="dim",
            ))
            continue

        if user_input.strip().lower() == "/reset":
            session.reset()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue

        try:
            response = _run_async(session.chat(user_input))
            console.print(
                f"\n[bold green]{agent.identity.avatar} {agent.identity.name}:[/bold green] "
                f"{response.content}\n"
            )
            console.print(
                f"[dim]({response.model} | {response.tokens_total} tokens | "
                f"${response.cost_usd:.4f} | {response.latency_ms}ms)[/dim]\n"
            )
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {e}\n")


@app.command("delete")
def delete(
    agent_id: str = typer.Argument(help="Agent ID to delete"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
) -> None:
    """Delete an agent permanently."""
    registry = _get_registry()

    try:
        agent = _run_async(registry.get(agent_id))
    except AgentNotFoundError:
        console.print(f"[red]Agent not found:[/red] {agent_id}")
        raise typer.Exit(1)

    if not force:
        confirm = typer.confirm(
            f"Delete agent '{agent.identity.name}' ({agent_id})? This cannot be undone."
        )
        if not confirm:
            console.print("[dim]Cancelled.[/dim]")
            return

    deleted = _run_async(registry.delete(agent_id))
    if deleted:
        console.print(f"[green]Deleted agent:[/green] {agent.identity.name} ({agent_id})")
    else:
        console.print(f"[red]Failed to delete agent:[/red] {agent_id}")


@app.command("export")
def export(
    agent_id: str = typer.Argument(help="Agent ID to export"),
    format: str = typer.Option("yaml", "--format", "-f", help="Export format (yaml)"),
    output: str = typer.Option("", "--output", "-o", help="Output file path"),
) -> None:
    """Export an agent's genome to YAML."""
    registry = _get_registry()

    try:
        yaml_str = _run_async(registry.export_yaml(agent_id))
    except AgentNotFoundError:
        console.print(f"[red]Agent not found:[/red] {agent_id}")
        raise typer.Exit(1)

    if output:
        Path(output).write_text(yaml_str, encoding="utf-8")
        console.print(f"[green]Exported to:[/green] {output}")
    else:
        console.print(yaml_str)


# ─── Helpers ──────────────────────────────────────────────────────────


def _format_agent_details(agent: AgentGenome) -> str:
    """Format agent details for display."""
    lines = [
        f"[bold]ID:[/bold]          {agent.identity.agent_id}",
        f"[bold]Domain:[/bold]      {agent.identity.domain.value}",
        f"[bold]Status:[/bold]      {agent.status.value}",
        f"[bold]Generation:[/bold]  G{agent.versioning.generation}",
        f"[bold]Model:[/bold]       {agent.llm.primary_model}",
        f"[bold]Fallback:[/bold]    {agent.llm.fallback_model or 'None'}",
        f"[bold]Temperature:[/bold] {agent.llm.temperature}",
        f"[bold]Tags:[/bold]        {', '.join(agent.identity.tags) or 'None'}",
        "",
        "[bold]Description:[/bold]",
        f"  {agent.identity.description}",
        "",
        "[bold]Capabilities:[/bold]",
        f"  Primary:    {', '.join(agent.capabilities.primary) or 'None'}",
        f"  Secondary:  {', '.join(agent.capabilities.secondary) or 'None'}",
        f"  Developing: {', '.join(agent.capabilities.developing) or 'None'}",
        "",
        "[bold]Personality:[/bold]",
        f"  Warmth: {agent.personality.warmth:.2f}  |  Formality: {agent.personality.formality:.2f}  |  Humor: {agent.personality.humor:.2f}",
        f"  Assert: {agent.personality.assertiveness:.2f}  |  Creative:  {agent.personality.creativity:.2f}  |  Analytical: {agent.personality.analytical:.2f}",
        f"  Empathy: {agent.personality.empathy:.2f} |  Persist:   {agent.personality.persistence:.2f}  |  Autonomy: {agent.personality.autonomy:.2f}",
    ]

    if agent.lineage.parents:
        lines.extend([
            "",
            "[bold]Lineage:[/bold]",
            f"  Parents:  {', '.join(agent.lineage.parents)}",
            f"  Method:   {agent.lineage.breeding_method or 'N/A'}",
            f"  Dominant:  {agent.lineage.dominant_parent or 'N/A'}",
        ])

    if agent.fitness_score is not None:
        lines.extend(["", f"[bold]Fitness Score:[/bold] {agent.fitness_score:.3f}"])

    lines.extend([
        "",
        f"[bold]Budget:[/bold] ${agent.budget.max_daily_cost_usd}/day | {agent.budget.max_daily_tokens:,} tokens/day",
        f"[bold]Breedable:[/bold] {'Yes' if agent.breeding.breedable else 'No'}",
    ])

    return "\n".join(lines)
