"""agentbreeding CLI — main entry point."""

import typer

from agentbreeding.cli.commands.agent import app as agent_app
from agentbreeding.cli.commands.breed import app as breed_app
from agentbreeding.cli.commands.eval import app as eval_app
from agentbreeding.cli.commands.evolve import app as evolve_app
from agentbreeding.cli.commands.tool import app as tool_app
from agentbreeding.cli.commands.kb import app as kb_app
from agentbreeding.version import __version__

app = typer.Typer(
    name="agentbreeding",
    help="agentbreeding — The AI Agent Breeding Platform. Create, breed & evolve AI agents.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

# Register command groups
app.add_typer(agent_app, name="agent", help="Create, manage, and chat with agents.")
app.add_typer(breed_app, name="breed", help="Breed, mutate, and fuse agents.")
app.add_typer(eval_app, name="eval", help="Evaluate agents and view rankings.")
app.add_typer(evolve_app, name="evolve", help="Run evolution epochs and check status.")
app.add_typer(tool_app, name="tool", help="Manage tool plugins.")
app.add_typer(kb_app, name="kb", help="Manage knowledge bases.")


@app.command()
def version() -> None:
    """Show the agentbreeding version."""
    typer.echo(f"agentbreeding v{__version__}")


@app.callback()
def main() -> None:
    """agentbreeding — The AI Agent Breeding Platform."""
    pass


if __name__ == "__main__":
    app()
