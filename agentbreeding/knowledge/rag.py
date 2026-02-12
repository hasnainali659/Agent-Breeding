"""RAG Retrieval — augments agent prompts with relevant knowledge.

Searches the agent's configured knowledge bases and injects relevant
context into the system prompt before calling the LLM.
"""

from __future__ import annotations

from typing import Any

from agentbreeding.knowledge.vector_store import SearchResult, VectorStore
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.knowledge.rag")


class RAGRetriever:
    """Retrieval-Augmented Generation — fetches relevant context for agent prompts."""

    def __init__(self, stores: dict[str, VectorStore] | None = None):
        self._stores: dict[str, VectorStore] = stores or {}

    def register_store(self, kb_id: str, store: VectorStore) -> None:
        """Register a vector store for RAG retrieval."""
        self._stores[kb_id] = store

    async def retrieve(
        self,
        query: str,
        kb_ids: list[str] | None = None,
        top_k: int = 5,
        min_score: float = 0.3,
    ) -> list[RAGContext]:
        """Retrieve relevant documents from knowledge bases.

        Args:
            query: The user's query or task.
            kb_ids: Specific knowledge bases to search. None = search all.
            top_k: Maximum results per knowledge base.
            min_score: Minimum relevance score threshold.

        Returns:
            List of RAGContext objects with relevant content.
        """
        contexts: list[RAGContext] = []
        search_stores = (
            {k: v for k, v in self._stores.items() if k in kb_ids}
            if kb_ids
            else self._stores
        )

        for kb_id, store in search_stores.items():
            try:
                results = await store.search(query, top_k=top_k)
                for r in results:
                    if r.score >= min_score:
                        contexts.append(RAGContext(
                            content=r.document.content,
                            source=r.document.source or kb_id,
                            kb_id=kb_id,
                            score=r.score,
                            metadata=r.document.metadata,
                        ))
            except Exception as e:
                logger.warning(f"RAG search failed for KB '{kb_id}': {e}")

        # Sort by score (best first) and deduplicate
        contexts.sort(key=lambda c: c.score, reverse=True)
        return contexts[:top_k]

    def build_context_prompt(
        self,
        contexts: list[RAGContext],
        max_tokens: int = 2000,
    ) -> str:
        """Build a context injection string from RAG results.

        This string is prepended to the user message in the LLM call.
        """
        if not contexts:
            return ""

        lines: list[str] = ["RELEVANT CONTEXT (from your knowledge bases):"]
        total_chars = 0
        char_limit = max_tokens * 4  # Rough token-to-char estimate

        for i, ctx in enumerate(contexts, 1):
            entry = f"\n[{i}] (from {ctx.source}, relevance: {ctx.score:.2f}):\n{ctx.content}"
            if total_chars + len(entry) > char_limit:
                break
            lines.append(entry)
            total_chars += len(entry)

        lines.append("\n---\nUse the above context to inform your response. Cite sources when relevant.")
        return "\n".join(lines)


class RAGContext:
    """A single piece of retrieved context."""

    def __init__(
        self,
        content: str,
        source: str = "",
        kb_id: str = "",
        score: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ):
        self.content = content
        self.source = source
        self.kb_id = kb_id
        self.score = score
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"RAGContext(kb={self.kb_id}, score={self.score:.2f}, len={len(self.content)})"
