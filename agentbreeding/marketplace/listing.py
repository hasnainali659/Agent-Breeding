"""Marketplace Listing — publish, browse, search agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agentbreeding.core.database import Database
from agentbreeding.core.registry import AgentNotFoundError, AgentRegistry
from agentbreeding.utils.yaml_loader import genome_to_dict


class MarketplaceListing:
    """Manages marketplace listings for agents."""

    def __init__(self) -> None:
        self._collection = Database.get_db().marketplace_listings

    async def publish(
        self,
        agent_id: str,
        name: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        pricing_type: str = "free",
        price_usd: float = 0.0,
        org_id: str | None = None,
    ) -> dict[str, Any]:
        """Publish an agent to the marketplace."""
        registry = AgentRegistry()
        agent = await registry.get(agent_id)

        # Sanitize genome (strip API keys and sensitive config)
        genome_data = genome_to_dict(agent, exclude_runtime=True)
        for tool in genome_data.get("tools", []):
            tool["config"] = {}  # Strip all tool configs

        listing = {
            "_id": f"market_{agent_id[:12]}",
            "agent_id": agent_id,
            "org_id": org_id,
            "name": name or agent.identity.name,
            "description": description or agent.identity.description,
            "domain": agent.identity.domain.value,
            "tags": tags or agent.identity.tags,
            "genome_snapshot": genome_data,
            "fitness_score": agent.fitness_score,
            "generation": agent.versioning.generation,
            "clone_count": 0,
            "reviews": {"avg_rating": 0.0, "count": 0},
            "pricing": {"type": pricing_type, "price_usd": price_usd},
            "breeding_compatibility": [
                d.value for d in agent.breeding.compatible_domains
            ],
            "published_at": datetime.now(timezone.utc).isoformat(),
        }

        await self._collection.insert_one(listing)
        return {"listing_id": listing["_id"], "name": listing["name"], "status": "published"}

    async def search(
        self,
        query: str | None = None,
        domain: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Search marketplace listings."""
        filter_q: dict[str, Any] = {}
        if domain:
            filter_q["domain"] = domain
        if query:
            filter_q["$text"] = {"$search": query}

        cursor = self._collection.find(filter_q).sort("clone_count", -1).limit(limit)
        results: list[dict[str, Any]] = []
        async for doc in cursor:
            doc.pop("genome_snapshot", None)  # Don't return full genome in search
            results.append(doc)
        return results

    async def get(self, listing_id: str) -> dict[str, Any] | None:
        """Get a marketplace listing by ID."""
        return await self._collection.find_one({"_id": listing_id})

    async def increment_clone_count(self, listing_id: str) -> None:
        """Increment clone counter."""
        await self._collection.update_one(
            {"_id": listing_id},
            {"$inc": {"clone_count": 1}},
        )
