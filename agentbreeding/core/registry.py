"""Agent Registry — CRUD operations for managing agent genomes.

The registry is the central service for creating, reading, updating,
deleting, listing, and searching agents. It wraps the database layer
with business logic and validation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentbreeding.core.database import AgentRepository, BreedingRepository, Database
from agentbreeding.models.genome import AgentGenome, AgentStatus, Identity
from agentbreeding.utils.id_generator import generate_agent_id
from agentbreeding.utils.yaml_loader import (
    genome_to_dict,
    genome_to_yaml,
    load_genome_yaml,
    parse_genome_dict,
)


class AgentNotFoundError(Exception):
    """Raised when an agent cannot be found."""
    pass


class AgentRegistry:
    """Central service for managing agent genomes.

    Provides high-level CRUD operations with validation,
    versioning, and status management.
    """

    def __init__(self, repo: AgentRepository | None = None):
        self._repo = repo or AgentRepository()

    # ─── Create ─────────────────────────────────────────────────────

    async def create_from_yaml(
        self,
        yaml_path: str | Path,
        org_id: str | None = None,
    ) -> AgentGenome:
        """Create an agent from a YAML genome file.

        Args:
            yaml_path: Path to the YAML genome file.
            org_id: Organization to assign this agent to.

        Returns:
            The created AgentGenome with generated ID.
        """
        genome = load_genome_yaml(yaml_path)
        return await self._persist_genome(genome, org_id)

    async def create_from_dict(
        self,
        data: dict[str, Any],
        org_id: str | None = None,
    ) -> AgentGenome:
        """Create an agent from a dictionary (e.g., from API request).

        Args:
            data: Genome data as a dictionary.
            org_id: Organization to assign this agent to.

        Returns:
            The created AgentGenome with generated ID.
        """
        genome = parse_genome_dict(data)
        return await self._persist_genome(genome, org_id)

    async def create_from_genome(
        self,
        genome: AgentGenome,
        org_id: str | None = None,
    ) -> AgentGenome:
        """Persist an already-constructed AgentGenome.

        Args:
            genome: A validated AgentGenome instance.
            org_id: Organization to assign this agent to.

        Returns:
            The persisted AgentGenome.
        """
        return await self._persist_genome(genome, org_id)

    async def _persist_genome(
        self, genome: AgentGenome, org_id: str | None
    ) -> AgentGenome:
        """Common persistence logic for all create methods."""
        # Ensure unique agent_id
        if not genome.identity.agent_id:
            genome.identity.agent_id = generate_agent_id()

        # Set org and status
        genome.org_id = org_id
        genome.status = AgentStatus.ACTIVE

        # Set timestamps
        now = datetime.now(timezone.utc)
        genome.versioning.created_at = now
        genome.versioning.updated_at = now

        # Serialize and store
        data = genome_to_dict(genome)
        await self._repo.insert(data)

        return genome

    # ─── Read ───────────────────────────────────────────────────────

    async def get(self, agent_id: str) -> AgentGenome:
        """Get an agent by ID (supports partial ID matching).

        Args:
            agent_id: The agent's unique identifier (full or partial prefix).

        Returns:
            The AgentGenome.

        Raises:
            AgentNotFoundError: If agent doesn't exist or multiple matches.
        """
        # Try exact match first
        data = await self._repo.get(agent_id)

        # If not found, try partial prefix match
        if not data and len(agent_id) < 36:
            data = await self._resolve_partial_id(agent_id)

        if not data:
            raise AgentNotFoundError(f"Agent not found: {agent_id}")

        data.pop("_id", None)
        data.pop("created_at", None)
        data.pop("updated_at", None)
        return AgentGenome.model_validate(data)

    async def _resolve_partial_id(self, partial_id: str) -> dict[str, Any] | None:
        """Resolve a partial agent ID to a full document.

        Searches for agents whose ID starts with the given prefix.
        Returns the match if exactly one is found, None otherwise.
        """
        collection = self._repo._collection
        cursor = collection.find(
            {"_id": {"$regex": f"^{partial_id}"}},
            limit=2,  # Only need to know if there's 0, 1, or 2+ matches
        )
        matches = await cursor.to_list(length=2)

        if len(matches) == 1:
            return matches[0]
        return None  # 0 or ambiguous (2+)

    async def exists(self, agent_id: str) -> bool:
        """Check if an agent exists."""
        data = await self._repo.get(agent_id)
        return data is not None

    # ─── Update ─────────────────────────────────────────────────────

    async def update(self, agent_id: str, updates: dict[str, Any]) -> AgentGenome:
        """Update specific fields of an agent genome.

        Args:
            agent_id: The agent to update.
            updates: Dictionary of fields to update (dot notation supported).

        Returns:
            The updated AgentGenome.

        Raises:
            AgentNotFoundError: If agent doesn't exist.
        """
        if not await self.exists(agent_id):
            raise AgentNotFoundError(f"Agent not found: {agent_id}")

        await self._repo.update(agent_id, updates)
        return await self.get(agent_id)

    async def set_status(self, agent_id: str, status: AgentStatus) -> AgentGenome:
        """Change an agent's lifecycle status."""
        return await self.update(agent_id, {"status": status.value})

    async def update_fitness(self, agent_id: str, fitness_score: float) -> None:
        """Update an agent's fitness score."""
        await self._repo.update(agent_id, {"fitness_score": fitness_score})

    # ─── Delete ─────────────────────────────────────────────────────

    async def delete(self, agent_id: str) -> bool:
        """Permanently delete an agent.

        For soft-delete, use set_status(agent_id, AgentStatus.RETIRED) instead.

        Args:
            agent_id: The agent to delete.

        Returns:
            True if deleted, False if not found.
        """
        return await self._repo.delete(agent_id)

    # ─── List & Search ──────────────────────────────────────────────

    async def list(
        self,
        org_id: str | None = None,
        domain: str | None = None,
        status: str | None = None,
        tags: list[str] | None = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[AgentGenome]:
        """List agents with optional filters.

        Args:
            org_id: Filter by organization.
            domain: Filter by domain (e.g., "sales").
            status: Filter by status (e.g., "active").
            tags: Filter by tags (agent must have ALL specified tags).
            skip: Pagination offset.
            limit: Maximum results.

        Returns:
            List of AgentGenome instances.
        """
        docs = await self._repo.list(
            org_id=org_id, domain=domain, status=status, tags=tags,
            skip=skip, limit=limit,
        )
        genomes = []
        for doc in docs:
            doc.pop("_id", None)
            doc.pop("created_at", None)
            doc.pop("updated_at", None)
            try:
                genomes.append(AgentGenome.model_validate(doc))
            except Exception:
                continue  # Skip malformed documents
        return genomes

    async def search(
        self,
        query: str,
        org_id: str | None = None,
        limit: int = 20,
    ) -> list[AgentGenome]:
        """Full-text search across agent names, descriptions, and tags.

        Args:
            query: Search query string.
            org_id: Filter by organization.
            limit: Maximum results.

        Returns:
            List of matching AgentGenome instances.
        """
        docs = await self._repo.search(query, org_id=org_id, limit=limit)
        genomes = []
        for doc in docs:
            doc.pop("_id", None)
            doc.pop("score", None)
            doc.pop("created_at", None)
            doc.pop("updated_at", None)
            try:
                genomes.append(AgentGenome.model_validate(doc))
            except Exception:
                continue
        return genomes

    async def count(self, org_id: str | None = None, status: str | None = None) -> int:
        """Count agents."""
        return await self._repo.count(org_id=org_id, status=status)

    # ─── Export ─────────────────────────────────────────────────────

    async def export_yaml(self, agent_id: str) -> str:
        """Export an agent's genome as YAML string."""
        genome = await self.get(agent_id)
        return genome_to_yaml(genome)

    async def export_to_file(self, agent_id: str, path: str | Path) -> Path:
        """Export an agent's genome to a YAML file."""
        yaml_str = await self.export_yaml(agent_id)
        path = Path(path)
        path.write_text(yaml_str, encoding="utf-8")
        return path
