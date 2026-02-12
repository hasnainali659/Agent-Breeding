"""Leaderboard — ranks agents by fitness score with filtering and sorting."""

from __future__ import annotations

from dataclasses import dataclass

from agentbreeding.core.database import EvalRepository
from agentbreeding.core.registry import AgentRegistry
from agentbreeding.models.genome import AgentGenome


@dataclass
class LeaderboardEntry:
    """A single entry in the leaderboard."""

    rank: int
    agent_id: str
    agent_name: str
    domain: str
    generation: int
    fitness_score: float
    quality: float = 0.0
    accuracy: float = 0.0
    efficiency: float = 0.0
    status: str = "active"


class Leaderboard:
    """Agent ranking system based on fitness scores."""

    def __init__(
        self,
        registry: AgentRegistry | None = None,
        eval_repo: EvalRepository | None = None,
    ):
        self._registry = registry or AgentRegistry()
        self._eval_repo = eval_repo or EvalRepository()

    async def get_rankings(
        self,
        domain: str | None = None,
        org_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[LeaderboardEntry]:
        """Get agent rankings, optionally filtered.

        Args:
            domain: Filter by agent domain.
            org_id: Filter by organization.
            status: Filter by agent status (active/archived/retired).
            limit: Maximum entries to return.

        Returns:
            Sorted list of LeaderboardEntry.
        """
        # Get agents from registry
        agents = await self._registry.list(
            org_id=org_id,
            domain=domain,
            status=status or "active",
            limit=limit * 2,  # Get extra in case some have no fitness
        )

        # Filter to agents with fitness scores and sort
        scored_agents = [a for a in agents if a.fitness_score is not None]
        scored_agents.sort(key=lambda a: a.fitness_score or 0, reverse=True)

        # Also include agents without fitness (at the end)
        unscored = [a for a in agents if a.fitness_score is None]

        entries: list[LeaderboardEntry] = []
        for rank, agent in enumerate(scored_agents[:limit], start=1):
            # Try to get breakdown from latest eval
            breakdown = await self._get_breakdown(agent.identity.agent_id)

            entries.append(LeaderboardEntry(
                rank=rank,
                agent_id=agent.identity.agent_id,
                agent_name=f"{agent.identity.avatar} {agent.identity.name}",
                domain=agent.identity.domain.value,
                generation=agent.versioning.generation,
                fitness_score=agent.fitness_score or 0.0,
                quality=breakdown.get("quality", 0.0),
                accuracy=breakdown.get("accuracy", 0.0),
                efficiency=breakdown.get("efficiency", 0.0),
                status=agent.status.value,
            ))

        # Add unscored agents at the end
        for agent in unscored[:max(0, limit - len(entries))]:
            entries.append(LeaderboardEntry(
                rank=len(entries) + 1,
                agent_id=agent.identity.agent_id,
                agent_name=f"{agent.identity.avatar} {agent.identity.name}",
                domain=agent.identity.domain.value,
                generation=agent.versioning.generation,
                fitness_score=0.0,
                status=agent.status.value,
            ))

        return entries

    async def _get_breakdown(self, agent_id: str) -> dict[str, float]:
        """Get fitness breakdown from latest eval result."""
        try:
            result = await self._eval_repo.get_latest(agent_id)
            if result and "breakdown" in result:
                return result["breakdown"]
        except Exception:
            pass
        return {}
