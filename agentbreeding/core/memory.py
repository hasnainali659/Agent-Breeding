"""Three-Tier Memory System for agents.

Tier 1: Short-term (working memory) — in-memory, session-scoped
Tier 2: Long-term (episodic memory) — persistent per-agent, vector-backed
Tier 3: Shared (collective memory) — cross-agent, organization-wide
"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.memory")


# ─── Tier 1: Short-Term Memory (Working Memory) ──────────────────────


class ShortTermMemory:
    """In-memory working memory for a single agent session.

    Stores recent conversation context, active task state, and scratch data.
    Scoped per-agent, per-session. Lost when session ends.
    """

    def __init__(self, max_items: int = 100):
        self._store: OrderedDict[str, Any] = OrderedDict()
        self._max_items = max_items

    def set(self, key: str, value: Any) -> None:
        """Store a value in working memory."""
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        # Evict oldest if over capacity
        while len(self._store) > self._max_items:
            self._store.popitem(last=False)

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a value from working memory."""
        return self._store.get(key, default)

    def has(self, key: str) -> bool:
        return key in self._store

    def delete(self, key: str) -> None:
        self._store.pop(key, None)

    def clear(self) -> None:
        self._store.clear()

    def all(self) -> dict[str, Any]:
        return dict(self._store)

    @property
    def size(self) -> int:
        return len(self._store)


# ─── Tier 2: Long-Term Memory (Episodic Memory) ──────────────────────


class LongTermMemory:
    """Persistent per-agent memory backed by vector store.

    Stores learned patterns, interaction summaries, and strategies.
    Persists across sessions. Searchable by semantic similarity.
    """

    def __init__(self, agent_id: str, store: Any = None):
        self._agent_id = agent_id
        self._store = store  # VectorStore instance (optional)
        # In-memory fallback if no vector store
        self._local: list[MemoryEntry] = []

    async def remember(
        self,
        content: str,
        memory_type: str = "interaction",
        metadata: dict[str, Any] | None = None,
        importance: float = 0.5,
    ) -> None:
        """Store a memory entry.

        Args:
            content: What to remember.
            memory_type: Category (interaction, insight, strategy, fact).
            metadata: Additional context.
            importance: 0.0-1.0 how important this memory is.
        """
        entry = MemoryEntry(
            agent_id=self._agent_id,
            content=content,
            memory_type=memory_type,
            metadata=metadata or {},
            importance=importance,
        )
        self._local.append(entry)

        if self._store:
            try:
                await self._store.add(
                    doc_id=f"mem_{self._agent_id}_{len(self._local):06d}",
                    content=content,
                    metadata={
                        "agent_id": self._agent_id,
                        "memory_type": memory_type,
                        "importance": importance,
                        **(metadata or {}),
                    },
                )
            except Exception as e:
                logger.warning(f"Failed to persist memory to vector store: {e}")

    async def recall(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Search memories by semantic similarity."""
        if self._store:
            try:
                results = await self._store.search(query, top_k=top_k)
                return [
                    MemoryEntry(
                        agent_id=self._agent_id,
                        content=r.document.content,
                        memory_type=r.document.metadata.get("memory_type", "unknown"),
                        metadata=r.document.metadata,
                        importance=r.document.metadata.get("importance", 0.5),
                    )
                    for r in results
                ]
            except Exception:
                pass

        # Fallback: simple text matching on local memory
        matches: list[MemoryEntry] = []
        query_lower = query.lower()
        for entry in reversed(self._local):
            if query_lower in entry.content.lower():
                matches.append(entry)
            if len(matches) >= top_k:
                break
        return matches

    async def get_recent(self, n: int = 10) -> list[MemoryEntry]:
        """Get the N most recent memories."""
        return list(reversed(self._local[-n:]))

    @property
    def size(self) -> int:
        return len(self._local)


# ─── Tier 3: Shared Memory (Collective / Cross-Agent) ────────────────


class SharedMemory:
    """Cross-agent shared memory for an organization.

    Stores agent-to-agent messages, shared context, customer profiles,
    and organizational knowledge accessible to all agents.
    """

    def __init__(self, org_id: str = "default"):
        self._org_id = org_id
        self._store: list[SharedMemoryEntry] = []

    async def write(
        self,
        content: str,
        author_agent_id: str,
        entry_type: str = "message",
        target_agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Write to shared memory.

        Args:
            content: The content to share.
            author_agent_id: Agent that wrote this.
            entry_type: Type (message, handoff, context, profile).
            target_agent_id: Specific target agent, or None for broadcast.
            metadata: Additional context.
        """
        entry = SharedMemoryEntry(
            org_id=self._org_id,
            author_agent_id=author_agent_id,
            target_agent_id=target_agent_id,
            content=content,
            entry_type=entry_type,
            metadata=metadata or {},
        )
        self._store.append(entry)

    async def read(
        self,
        agent_id: str | None = None,
        entry_type: str | None = None,
        limit: int = 20,
    ) -> list[SharedMemoryEntry]:
        """Read from shared memory.

        Args:
            agent_id: Filter by target agent (or None for all).
            entry_type: Filter by entry type.
            limit: Maximum entries.
        """
        results: list[SharedMemoryEntry] = []
        for entry in reversed(self._store):
            if agent_id and entry.target_agent_id and entry.target_agent_id != agent_id:
                continue
            if entry_type and entry.entry_type != entry_type:
                continue
            results.append(entry)
            if len(results) >= limit:
                break
        return results

    async def read_handoffs(self, agent_id: str) -> list[SharedMemoryEntry]:
        """Read handoff messages targeted at a specific agent."""
        return await self.read(agent_id=agent_id, entry_type="handoff")

    @property
    def size(self) -> int:
        return len(self._store)


# ─── Data Classes ─────────────────────────────────────────────────────


class MemoryEntry:
    """A single long-term memory entry."""

    def __init__(
        self,
        agent_id: str,
        content: str,
        memory_type: str = "interaction",
        metadata: dict[str, Any] | None = None,
        importance: float = 0.5,
        timestamp: datetime | None = None,
    ):
        self.agent_id = agent_id
        self.content = content
        self.memory_type = memory_type
        self.metadata = metadata or {}
        self.importance = importance
        self.timestamp = timestamp or datetime.now(timezone.utc)

    def __repr__(self) -> str:
        return f"MemoryEntry(type={self.memory_type}, len={len(self.content)}, imp={self.importance})"


class SharedMemoryEntry:
    """A single shared memory entry."""

    def __init__(
        self,
        org_id: str,
        author_agent_id: str,
        content: str,
        entry_type: str = "message",
        target_agent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ):
        self.org_id = org_id
        self.author_agent_id = author_agent_id
        self.target_agent_id = target_agent_id
        self.content = content
        self.entry_type = entry_type
        self.metadata = metadata or {}
        self.timestamp = timestamp or datetime.now(timezone.utc)

    def __repr__(self) -> str:
        return f"SharedMemoryEntry(from={self.author_agent_id}, type={self.entry_type})"


# ─── Memory Manager ──────────────────────────────────────────────────


class MemoryManager:
    """Manages all three memory tiers for an agent."""

    def __init__(
        self,
        agent_id: str,
        org_id: str = "default",
        long_term_store: Any = None,
    ):
        self.short_term = ShortTermMemory()
        self.long_term = LongTermMemory(agent_id, store=long_term_store)
        self.shared = SharedMemory(org_id)
