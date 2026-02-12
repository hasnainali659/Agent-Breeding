"""Marketplace Clone — clone a marketplace agent into your organization."""

from __future__ import annotations

from typing import Any

from agentbreeding.core.registry import AgentRegistry
from agentbreeding.marketplace.listing import MarketplaceListing
from agentbreeding.utils.id_generator import generate_agent_id
from agentbreeding.utils.yaml_loader import parse_genome_dict


class MarketplaceCloner:
    """Clones marketplace agents into an organization's registry."""

    def __init__(self) -> None:
        self._listing = MarketplaceListing()
        self._registry = AgentRegistry()

    async def clone(
        self,
        listing_id: str,
        org_id: str | None = None,
    ) -> dict[str, Any]:
        """Clone a marketplace agent into the organization.

        Creates a new agent with a fresh ID but the same genome.
        """
        listing = await self._listing.get(listing_id)
        if not listing:
            raise ValueError(f"Marketplace listing not found: {listing_id}")

        genome_data = listing.get("genome_snapshot", {})
        if not genome_data:
            raise ValueError("Listing has no genome data")

        # Generate fresh identity
        genome_data["identity"]["agent_id"] = generate_agent_id()
        genome_data["identity"]["name"] = f"{listing['name']} (clone)"

        # Clear lineage (this is a fresh start in the new org)
        genome_data["lineage"] = {
            "parents": None,
            "breeding_method": None,
            "lineage_depth": 0,
        }

        genome = parse_genome_dict(genome_data)
        agent = await self._registry.create_from_genome(genome, org_id=org_id)

        # Increment clone count
        await self._listing.increment_clone_count(listing_id)

        return {
            "agent_id": agent.identity.agent_id,
            "name": agent.identity.name,
            "cloned_from": listing_id,
            "status": "cloned",
        }
