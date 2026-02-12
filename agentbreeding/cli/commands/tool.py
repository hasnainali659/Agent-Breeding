"""CLI commands for tool management — list, install, test."""

from __future__ import annotations

import asyncio
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agentbreeding.tools.registry import get_tool_registry

app = typer.Typer(no_args_is_help=True)
console = Console()


def _run_async(coro):  # type: ignore[no-untyped-def]
    return asyncio.get_event_loop().run_until_complete(coro)


@app.command("list")
def list_tools() -> None:
    """List all available tool plugins."""
    registry = get_tool_registry()
    registry.load_builtin_plugins()

    tools = registry.list_tools()
    if not tools:
        console.print("[dim]No tools registered.[/dim]")
        return

    table = Table(title="Available Tools", show_lines=True)
    table.add_column("ID", style="bold")
    table.add_column("Name")
    table.add_column("Description", max_width=60)
    table.add_column("Config", justify="center")
    table.add_column("Rate Limit", justify="right")

    for tool in tools:
        table.add_row(
            tool.tool_id,
            tool.name,
            tool.description[:60] + ("..." if len(tool.description) > 60 else ""),
            "[yellow]required[/yellow]" if tool.requires_config else "[green]none[/green]",
            str(tool.rate_limit_default),
        )

    console.print(table)


@app.command("install")
def install_tool(
    source: str = typer.Argument(help="Built-in tool ID or path to custom .py plugin"),
) -> None:
    """Install a tool plugin (built-in or custom file)."""
    from pathlib import Path

    registry = get_tool_registry()
    registry.load_builtin_plugins()

    path = Path(source)
    if path.exists() and path.suffix == ".py":
        # Custom plugin
        plugin = registry.load_plugin_from_file(path)
        if plugin:
            console.print(f"[green]Installed custom plugin:[/green] {plugin.tool_id} ({plugin.name})")
        else:
            console.print(f"[red]Failed to load plugin from:[/red] {source}")
            raise typer.Exit(1)
    elif registry.has(source):
        console.print(f"[green]Built-in tool already available:[/green] {source}")
    else:
        console.print(f"[red]Tool not found:[/red] {source}")
        console.print("\nAvailable built-in tools:")
        for tid in registry.list_ids():
            console.print(f"  {tid}")
        raise typer.Exit(1)


@app.command("test")
def test_tool(
    tool_id: str = typer.Argument(help="Tool ID to test"),
) -> None:
    """Test a tool's connectivity and basic operation."""
    registry = get_tool_registry()
    registry.load_builtin_plugins()

    if not registry.has(tool_id):
        console.print(f"[red]Tool not found:[/red] {tool_id}")
        raise typer.Exit(1)

    plugin = registry.get(tool_id)
    console.print(f"Testing tool: [bold]{plugin.name}[/bold] ({plugin.tool_id})")

    # Health check
    healthy = _run_async(plugin.health_check())
    if healthy:
        console.print("  Health check: [green]OK[/green]")
    else:
        console.print("  Health check: [red]FAILED[/red]")

    # Show schema
    schema = plugin.to_function_schema()
    console.print(f"  Parameters: {len(schema['function']['parameters'].get('properties', {}))} defined")
    console.print(f"  Permissions: {', '.join(plugin.available_permissions)}")
    console.print(f"  Requires config: {'Yes' if plugin.requires_config else 'No'}")
