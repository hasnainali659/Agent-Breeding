"""Population Manager — tracks active, archived, and retired agents.

Manages the agent population for evolution, enforcing population size limits
and providing population-level statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentbreeding.core.registry import AgentRegistry
from agentbreeding.models.genome import AgentGenome, AgentStatus


@dataclass
class PopulationStats:
    """Snapshot of population state."""

    active: int = 0
    archived: int = 0
    retired: int = 0
    total: int = 0
    avg_fitness: float = 0.0
    best_fitness: float = 0.0
    best_agent_id: str = ""
    avg_generation: float = 0.0


class PopulationManager:
    """Manages the agent population for evolutionary cycles.

    Tracks agent counts by status, enforces population limits,
    and provides agents sorted by fitness for selection.
    """

    def __init__(self, registry: AgentRegistry | None = None):
        self._registry = registry or AgentRegistry()

    async def get_stats(
        self, org_id: str | None = None, domain: str | None = None
    ) -> PopulationStats:
        """Get current population statistics."""
        active = await self._registry.list(org_id=org_id, domain=domain, status="active", limit=200)
        archived = await self._registry.list(org_id=org_id, domain=domain, status="archived", limit=200)
        retired = await self._registry.list(org_id=org_id, domain=domain, status="retired", limit=200)

        all_agents = active + archived + retired
        scored = [a for a in all_agents if a.fitness_score is not None]

        best = max(scored, key=lambda a: a.fitness_score or 0) if scored else None

        return PopulationStats(
            active=len(active),
            archived=len(archived),
            retired=len(retired),
            total=len(all_agents),
            avg_fitness=sum(a.fitness_score for a in scored) / len(scored) if scored else 0.0,
            best_fitness=best.fitness_score if best and best.fitness_score else 0.0,
            best_agent_id=best.identity.agent_id if best else "",
            avg_generation=sum(a.versioning.generation for a in all_agents) / len(all_agents) if all_agents else 0.0,
        )

    async def get_active(
        self, org_id: str | None = None, domain: str | None = None, limit: int = 100
    ) -> list[AgentGenome]:
        """Get all active agents, sorted by fitness (best first)."""
        agents = await self._registry.list(
            org_id=org_id, domain=domain, status="active", limit=limit
        )
        agents.sort(key=lambda a: a.fitness_score or 0.0, reverse=True)
        return agents

    async def get_scored_agents(
        self, org_id: str | None = None, domain: str | None = None
    ) -> list[AgentGenome]:
        """Get active agents that have fitness scores, sorted best-first."""
        agents = await self.get_active(org_id=org_id, domain=domain)
        return [a for a in agents if a.fitness_score is not None]

    async def promote(self, agent_id: str) -> None:
        """Promote an agent to active status."""
        await self._registry.set_status(agent_id, AgentStatus.ACTIVE)

    async def archive(self, agent_id: str) -> None:
        """Archive an agent (still available but not in active rotation)."""
        await self._registry.set_status(agent_id, AgentStatus.ARCHIVED)

    async def retire(self, agent_id: str) -> None:
        """Retire an agent (deactivated, kept for lineage records)."""
        await self._registry.set_status(agent_id, AgentStatus.RETIRED)

    async def apply_selection(
        self,
        agents: list[AgentGenome],
        promote_pct: float = 0.20,
        archive_pct: float = 0.60,
        retire_pct: float = 0.20,
        preserve_top_n: int = 1,
    ) -> dict[str, list[str]]:
        """Apply natural selection to a ranked population.

        Agents must be pre-sorted by fitness (best first).

        Args:
            agents: Agents sorted by fitness, best first.
            promote_pct: Top % to keep active.
            archive_pct: Middle % to archive.
            retire_pct: Bottom % to retire.
            preserve_top_n: Always keep top N agents regardless (elitism).

        Returns:
            Dict with lists of agent IDs by action taken.
        """
        n = len(agents)
        if n == 0:
            return {"promoted": [], "archived": [], "retired": []}

        promote_count = max(preserve_top_n, int(n * promote_pct))
        retire_count = max(0, int(n * retire_pct))
        # archive_count = remainder

        promoted: list[str] = []
        archived: list[str] = []
        retired: list[str] = []

        for i, agent in enumerate(agents):
            aid = agent.identity.agent_id
            if i < promote_count:
                await self.promote(aid)
                promoted.append(aid)
            elif i >= n - retire_count:
                await self.retire(aid)
                retired.append(aid)
            else:
                await self.archive(aid)
                archived.append(aid)

        return {"promoted": promoted, "archived": archived, "retired": retired}
