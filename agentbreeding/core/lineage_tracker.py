"""Lineage Tracker — builds and queries family trees from the database.

Traverses breeding history to construct complete ancestry/descendancy graphs.
"""

from __future__ import annotations

from agentbreeding.core.database import AgentRepository, BreedingRepository, Database
from agentbreeding.models.lineage import FamilyTree, LineageNode


class LineageTracker:
    """Builds family trees from breeding history in the database."""

    def __init__(
        self,
        agent_repo: AgentRepository | None = None,
        breeding_repo: BreedingRepository | None = None,
    ):
        self._agents = agent_repo or AgentRepository()
        self._breeding = breeding_repo or BreedingRepository()

    async def build_tree(self, agent_id: str) -> FamilyTree:
        """Build a complete family tree for an agent.

        Traverses both upward (ancestors) and downward (descendants).

        Args:
            agent_id: Root agent to build tree from.

        Returns:
            FamilyTree with all reachable nodes.
        """
        tree = FamilyTree(root_agent_id=agent_id)
        visited: set[str] = set()

        await self._traverse(agent_id, tree, visited)

        return tree

    async def _traverse(
        self,
        agent_id: str,
        tree: FamilyTree,
        visited: set[str],
    ) -> None:
        """Recursively traverse ancestors and descendants."""
        if agent_id in visited:
            return
        visited.add(agent_id)

        # Get agent data
        agent_data = await self._agents.get(agent_id)
        if not agent_data:
            return

        identity = agent_data.get("identity", {})
        versioning = agent_data.get("versioning", {})
        lineage = agent_data.get("lineage", {})

        node = LineageNode(
            agent_id=agent_id,
            name=identity.get("name", "Unknown"),
            generation=versioning.get("generation", 0),
            parent_ids=lineage.get("parents") or [],
            children_ids=[],
            breeding_method=lineage.get("breeding_method"),
            fitness_score=agent_data.get("fitness_score"),
            status=agent_data.get("status", "active"),
            domain=identity.get("domain", "custom"),
        )

        # Find children (agents that list this agent as a parent)
        children_records = await self._breeding.get_by_parent(agent_id)
        for record in children_records:
            child_id = record.get("offspring_id")
            if child_id and child_id not in node.children_ids:
                node.children_ids.append(child_id)

        tree.add_node(node)

        # Traverse parents (ancestors)
        for parent_id in node.parent_ids:
            await self._traverse(parent_id, tree, visited)

        # Traverse children (descendants)
        for child_id in node.children_ids:
            await self._traverse(child_id, tree, visited)
