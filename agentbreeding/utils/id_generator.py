"""ID generation utilities for agents and other entities."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone


def generate_agent_id() -> str:
    """Generate a unique agent ID using UUID4."""
    return str(uuid.uuid4())


def generate_short_id() -> str:
    """Generate a short 8-character hex ID for display purposes."""
    return uuid.uuid4().hex[:8]


def generate_offspring_name(
    parent_a_name: str,
    parent_b_name: str | None,
    generation: int,
) -> str:
    """Auto-generate a name for a bred offspring.

    Format: "{ParentA}-{ParentB}-G{gen}-{short_id}"
    e.g., "SalesCloser-CopyWriter-G1-a3f2"
    """
    short_id = generate_short_id()[:4]

    # Shorten parent names to first meaningful word
    def shorten(name: str) -> str:
        # Take first 12 chars, strip trailing hyphens
        return name.replace(" ", "-")[:12].rstrip("-")

    a_short = shorten(parent_a_name)
    if parent_b_name:
        b_short = shorten(parent_b_name)
        return f"{a_short}-{b_short}-G{generation}-{short_id}"
    else:
        return f"{a_short}-mutant-G{generation}-{short_id}"


def generate_run_id() -> str:
    """Generate a unique ID for an evaluation run."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    short = uuid.uuid4().hex[:6]
    return f"eval-{ts}-{short}"
