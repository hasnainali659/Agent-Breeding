"""CLI commands for knowledge base management — create, ingest, search."""

from __future__ import annotations

import asyncio
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

app = typer.Typer(no_args_is_help=True)
console = Console()


def _run_async(coro):  # type: ignore[no-untyped-def]
    return asyncio.get_event_loop().run_until_complete(coro)


@app.command("create")
def create_kb(
    name: str = typer.Option(..., "--name", "-n", help="Knowledge base name/ID"),
    kb_type: str = typer.Option("vector", "--type", "-t", help="Type: vector or structured"),
) -> None:
    """Create a new knowledge base."""
    from agentbreeding.knowledge.vector_store import VectorStore

    if kb_type == "vector":
        store = VectorStore(kb_id=name)
        _run_async(store.initialize())
        console.print(f"[green]Created vector knowledge base:[/green] {name}")
    elif kb_type == "structured":
        console.print(f"[green]Created structured knowledge base:[/green] {name}")
        console.print("[dim]  (Uses MongoDB collection 'kb_{name}')[/dim]")
    else:
        console.print(f"[red]Unknown type:[/red] {kb_type}. Use 'vector' or 'structured'.")
        raise typer.Exit(1)


@app.command("ingest")
def ingest(
    kb_id: str = typer.Argument(help="Knowledge base ID to ingest into"),
    file: str = typer.Option("", "--file", "-f", help="File to ingest"),
    directory: str = typer.Option("", "--directory", "-d", help="Directory to ingest"),
) -> None:
    """Ingest documents into a knowledge base."""
    from agentbreeding.knowledge.ingest import DocumentIngestor
    from agentbreeding.knowledge.vector_store import VectorStore

    if not file and not directory:
        console.print("[red]Provide --file or --directory[/red]")
        raise typer.Exit(1)

    store = VectorStore(kb_id=kb_id)
    _run_async(store.initialize())
    ingestor = DocumentIngestor(store)

    if file:
        result = _run_async(ingestor.ingest_file(file))
        if result.success:
            console.print(
                f"[green]Ingested:[/green] {result.file_name} "
                f"({result.chunks_created} chunks, {result.total_chars:,} chars)"
            )
        else:
            console.print(f"[red]Failed:[/red] {result.error}")

    if directory:
        results = _run_async(ingestor.ingest_directory(directory))
        total_chunks = 0
        for r in results:
            status = "[green]OK[/green]" if r.success else f"[red]FAIL: {r.error}[/red]"
            console.print(f"  {r.file_name}: {r.chunks_created} chunks {status}")
            total_chunks += r.chunks_created
        console.print(f"\n[bold]Total:[/bold] {total_chunks} chunks from {len(results)} files")


@app.command("search")
def search_kb(
    kb_id: str = typer.Argument(help="Knowledge base ID to search"),
    query: str = typer.Argument(help="Search query"),
    top_k: int = typer.Option(5, "--top", "-k", help="Number of results"),
) -> None:
    """Search a knowledge base."""
    from agentbreeding.knowledge.vector_store import VectorStore

    store = VectorStore(kb_id=kb_id)
    _run_async(store.initialize())

    results = _run_async(store.search(query, top_k=top_k))

    if not results:
        console.print("[dim]No results found.[/dim]")
        return

    for i, r in enumerate(results, 1):
        source = r.document.source or r.document.kb_id or "unknown"
        console.print(Panel(
            r.document.content[:300] + ("..." if len(r.document.content) > 300 else ""),
            title=f"[{i}] Score: {r.score:.3f} | Source: {source}",
            border_style="dim",
        ))
