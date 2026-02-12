"""Lineage and family tree models for tracking agent breeding history."""

from __future__ import annotations

from datetime import datetime, timezone

from pydantic import BaseModel, Field


class LineageNode(BaseModel):
    """A single node in the agent family tree."""

    agent_id: str
    name: str
    generation: int = Field(ge=0)
    parent_ids: list[str] = Field(default_factory=list)
    children_ids: list[str] = Field(default_factory=list)
    breeding_method: str | None = Field(default=None)
    fitness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    status: str = Field(default="active")
    domain: str = Field(default="custom")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FamilyTree(BaseModel):
    """Complete family tree for an agent lineage.

    Contains all ancestors and descendants reachable from the root agent.
    """

    root_agent_id: str = Field(description="The agent this tree was built from")
    nodes: dict[str, LineageNode] = Field(
        default_factory=dict, description="All nodes keyed by agent_id"
    )
    max_generation: int = Field(default=0, description="Deepest generation in the tree")
    total_agents: int = Field(default=0, description="Total agents in the lineage")

    def add_node(self, node: LineageNode) -> None:
        """Add or update a node in the family tree."""
        self.nodes[node.agent_id] = node
        self.max_generation = max(self.max_generation, node.generation)
        self.total_agents = len(self.nodes)

    def get_ancestors(self, agent_id: str) -> list[LineageNode]:
        """Get all ancestors of an agent (recursive parents)."""
        ancestors: list[LineageNode] = []
        node = self.nodes.get(agent_id)
        if not node:
            return ancestors

        for parent_id in node.parent_ids:
            parent = self.nodes.get(parent_id)
            if parent:
                ancestors.append(parent)
                ancestors.extend(self.get_ancestors(parent_id))
        return ancestors

    def get_descendants(self, agent_id: str) -> list[LineageNode]:
        """Get all descendants of an agent (recursive children)."""
        descendants: list[LineageNode] = []
        node = self.nodes.get(agent_id)
        if not node:
            return descendants

        for child_id in node.children_ids:
            child = self.nodes.get(child_id)
            if child:
                descendants.append(child)
                descendants.extend(self.get_descendants(child_id))
        return descendants

    def get_generation(self, gen: int) -> list[LineageNode]:
        """Get all agents of a specific generation."""
        return [n for n in self.nodes.values() if n.generation == gen]

    def to_ascii(self) -> str:
        """Render the family tree as ASCII art."""
        if not self.nodes:
            return "(empty tree)"

        lines: list[str] = []
        visited: set[str] = set()

        def render_node(agent_id: str, prefix: str = "", is_last: bool = True) -> None:
            if agent_id in visited:
                return
            visited.add(agent_id)

            node = self.nodes.get(agent_id)
            if not node:
                return

            connector = "└── " if is_last else "├── "
            fitness_str = f" (fitness: {node.fitness_score:.2f})" if node.fitness_score else ""
            status_icon = {"active": "+", "archived": "~", "retired": "-"}.get(node.status, "?")

            lines.append(
                f"{prefix}{connector}[{status_icon}] {node.name} (G{node.generation}){fitness_str}"
            )

            child_prefix = prefix + ("    " if is_last else "│   ")
            children = [
                cid for cid in node.children_ids
                if cid in self.nodes and cid not in visited
            ]
            for i, child_id in enumerate(children):
                render_node(child_id, child_prefix, i == len(children) - 1)

        # Find root nodes (generation 0 or no parents in tree)
        roots = [
            n for n in self.nodes.values()
            if not n.parent_ids or all(pid not in self.nodes for pid in n.parent_ids)
        ]
        roots.sort(key=lambda n: (n.generation, n.name))

        for i, root in enumerate(roots):
            render_node(root.agent_id, "", i == len(roots) - 1)

        return "\n".join(lines) if lines else "(empty tree)"
