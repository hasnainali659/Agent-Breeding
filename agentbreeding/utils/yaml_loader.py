"""YAML genome loader — load, validate, and parse agent genome files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agentbreeding.models.genome import AgentGenome, Identity
from agentbreeding.utils.id_generator import generate_agent_id


class GenomeLoadError(Exception):
    """Raised when a genome file cannot be loaded or parsed."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        self.errors = errors or []


def load_genome_yaml(path: str | Path) -> AgentGenome:
    """Load an agent genome from a YAML file.

    Args:
        path: Path to the YAML genome file.

    Returns:
        Validated AgentGenome instance.

    Raises:
        GenomeLoadError: If file is missing, malformed, or fails validation.
    """
    path = Path(path)

    if not path.suffix.lower() in (".yaml", ".yml"):
        raise GenomeLoadError(f"Expected .yaml/.yml file, got: {path.suffix}")

    if not path.exists():
        raise GenomeLoadError(f"Genome file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise GenomeLoadError(f"Failed to read genome file: {e}") from e

    return parse_genome_string(raw_text, source=str(path))


def parse_genome_string(raw_yaml: str, source: str = "<string>") -> AgentGenome:
    """Parse a genome from a YAML string.

    Args:
        raw_yaml: YAML content as a string.
        source: Source identifier for error messages.

    Returns:
        Validated AgentGenome instance.

    Raises:
        GenomeLoadError: If YAML is malformed or fails validation.
    """
    try:
        data = yaml.safe_load(raw_yaml)
    except yaml.YAMLError as e:
        raise GenomeLoadError(f"Invalid YAML in {source}: {e}") from e

    if not isinstance(data, dict):
        raise GenomeLoadError(f"Genome must be a YAML mapping, got {type(data).__name__}")

    return parse_genome_dict(data, source=source)


def parse_genome_dict(data: dict[str, Any], source: str = "<dict>") -> AgentGenome:
    """Parse a genome from a dictionary (already loaded from YAML/JSON).

    Handles auto-generation of missing fields like agent_id and timestamps.

    Args:
        data: Genome data as a dictionary.
        source: Source identifier for error messages.

    Returns:
        Validated AgentGenome instance.

    Raises:
        GenomeLoadError: If data fails validation.
    """
    # Auto-generate agent_id if not provided
    if "identity" in data:
        if isinstance(data["identity"], dict) and "agent_id" not in data["identity"]:
            data["identity"]["agent_id"] = generate_agent_id()
    else:
        # Minimal identity required
        raise GenomeLoadError(
            f"Genome from {source} is missing required 'identity' section. "
            "At minimum, 'identity.name' must be provided."
        )

    try:
        genome = AgentGenome.model_validate(data)
    except ValidationError as e:
        errors = []
        for err in e.errors():
            loc = " -> ".join(str(x) for x in err["loc"])
            errors.append(f"  {loc}: {err['msg']}")
        error_text = "\n".join(errors)
        raise GenomeLoadError(
            f"Genome validation failed ({source}):\n{error_text}",
            errors=errors,
        ) from e

    return genome


def genome_to_yaml(genome: AgentGenome, exclude_runtime: bool = True) -> str:
    """Serialize an AgentGenome back to YAML string.

    Args:
        genome: The genome to serialize.
        exclude_runtime: If True, exclude runtime metadata (status, fitness_score, org_id).

    Returns:
        YAML string representation.
    """
    exclude_fields = set()
    if exclude_runtime:
        exclude_fields = {"status", "fitness_score", "org_id"}

    data = genome.model_dump(
        exclude=exclude_fields,
        exclude_none=True,
        mode="json",
    )

    return yaml.dump(
        data,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )


def genome_to_dict(genome: AgentGenome, exclude_runtime: bool = False) -> dict[str, Any]:
    """Convert a genome to a plain dictionary (for MongoDB storage, etc.).

    Args:
        genome: The genome to convert.
        exclude_runtime: If True, exclude runtime metadata.

    Returns:
        Dictionary representation.
    """
    exclude_fields = set()
    if exclude_runtime:
        exclude_fields = {"status", "fitness_score", "org_id"}

    return genome.model_dump(exclude=exclude_fields, mode="json")
