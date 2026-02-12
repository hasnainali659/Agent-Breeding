"""Vector Knowledge Base — stores and retrieves documents via semantic search.

Supports Qdrant as the primary backend with an in-memory fallback for
development and testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentbreeding.knowledge.embeddings import cosine_similarity, embed_text, embed_texts
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.knowledge.vector")


@dataclass
class VectorDocument:
    """A document stored in the vector knowledge base."""

    id: str
    content: str
    embedding: list[float] = field(default_factory=list, repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    kb_id: str = ""


@dataclass
class SearchResult:
    """A single search result with relevance score."""

    document: VectorDocument
    score: float


class VectorStore:
    """Vector knowledge base for semantic document search.

    Uses Qdrant when available, falls back to in-memory store.
    """

    def __init__(self, kb_id: str, embedding_model: str = "text-embedding-3-small"):
        self.kb_id = kb_id
        self.embedding_model = embedding_model
        self._backend: _VectorBackend = _InMemoryBackend()
        self._initialized = False

    async def initialize(self, use_qdrant: bool = False, qdrant_url: str | None = None) -> None:
        """Initialize the vector store backend."""
        if use_qdrant and qdrant_url:
            try:
                self._backend = _QdrantBackend(self.kb_id, qdrant_url)
                await self._backend.ensure_collection()
                logger.info(f"Vector store '{self.kb_id}' using Qdrant at {qdrant_url}")
            except Exception as e:
                logger.warning(f"Qdrant unavailable, falling back to in-memory: {e}")
                self._backend = _InMemoryBackend()
        else:
            self._backend = _InMemoryBackend()
            logger.info(f"Vector store '{self.kb_id}' using in-memory backend")
        self._initialized = True

    async def add(
        self,
        doc_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        source: str = "",
    ) -> VectorDocument:
        """Add a document to the store.

        Generates embedding and stores the document.
        """
        embedding = await embed_text(content, self.embedding_model)
        doc = VectorDocument(
            id=doc_id,
            content=content,
            embedding=embedding,
            metadata=metadata or {},
            source=source,
            kb_id=self.kb_id,
        )
        await self._backend.upsert(doc)
        return doc

    async def add_batch(
        self,
        documents: list[dict[str, Any]],
    ) -> int:
        """Add multiple documents in batch.

        Each dict should have: id, content, and optionally metadata, source.
        """
        if not documents:
            return 0

        contents = [d["content"] for d in documents]
        embeddings = await embed_texts(contents, self.embedding_model)

        count = 0
        for doc_data, emb in zip(documents, embeddings):
            doc = VectorDocument(
                id=doc_data["id"],
                content=doc_data["content"],
                embedding=emb,
                metadata=doc_data.get("metadata", {}),
                source=doc_data.get("source", ""),
                kb_id=self.kb_id,
            )
            await self._backend.upsert(doc)
            count += 1

        return count

    async def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Semantic search — find documents most similar to query."""
        query_embedding = await embed_text(query, self.embedding_model)
        return await self._backend.search(query_embedding, top_k)

    async def get(self, doc_id: str) -> VectorDocument | None:
        """Get a specific document by ID."""
        return await self._backend.get(doc_id)

    async def delete(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        return await self._backend.delete(doc_id)

    async def count(self) -> int:
        """Get total document count."""
        return await self._backend.count()


# ─── Backend Interfaces ───────────────────────────────────────────────


class _VectorBackend:
    """Abstract vector store backend."""

    async def upsert(self, doc: VectorDocument) -> None: ...
    async def search(self, embedding: list[float], top_k: int) -> list[SearchResult]: ...
    async def get(self, doc_id: str) -> VectorDocument | None: ...
    async def delete(self, doc_id: str) -> bool: ...
    async def count(self) -> int: ...


class _InMemoryBackend(_VectorBackend):
    """In-memory vector store for development and testing."""

    def __init__(self) -> None:
        self._docs: dict[str, VectorDocument] = {}

    async def upsert(self, doc: VectorDocument) -> None:
        self._docs[doc.id] = doc

    async def search(self, embedding: list[float], top_k: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        for doc in self._docs.values():
            if doc.embedding:
                score = cosine_similarity(embedding, doc.embedding)
                results.append(SearchResult(document=doc, score=score))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    async def get(self, doc_id: str) -> VectorDocument | None:
        return self._docs.get(doc_id)

    async def delete(self, doc_id: str) -> bool:
        if doc_id in self._docs:
            del self._docs[doc_id]
            return True
        return False

    async def count(self) -> int:
        return len(self._docs)


class _QdrantBackend(_VectorBackend):
    """Qdrant-backed vector store for production use."""

    def __init__(self, collection_name: str, url: str):
        self.collection_name = collection_name
        self.url = url
        self._client: Any = None

    async def ensure_collection(self) -> None:
        from qdrant_client import AsyncQdrantClient
        from qdrant_client.models import Distance, VectorParams

        self._client = AsyncQdrantClient(url=self.url)
        collections = await self._client.get_collections()
        names = [c.name for c in collections.collections]

        if self.collection_name not in names:
            await self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
            )

    async def upsert(self, doc: VectorDocument) -> None:
        from qdrant_client.models import PointStruct

        if not self._client:
            return

        point = PointStruct(
            id=doc.id,
            vector=doc.embedding,
            payload={
                "content": doc.content,
                "metadata": doc.metadata,
                "source": doc.source,
                "kb_id": doc.kb_id,
            },
        )
        await self._client.upsert(collection_name=self.collection_name, points=[point])

    async def search(self, embedding: list[float], top_k: int) -> list[SearchResult]:
        if not self._client:
            return []

        results = await self._client.search(
            collection_name=self.collection_name,
            query_vector=embedding,
            limit=top_k,
        )
        return [
            SearchResult(
                document=VectorDocument(
                    id=str(r.id),
                    content=r.payload.get("content", ""),
                    metadata=r.payload.get("metadata", {}),
                    source=r.payload.get("source", ""),
                    kb_id=r.payload.get("kb_id", ""),
                ),
                score=r.score,
            )
            for r in results
        ]

    async def get(self, doc_id: str) -> VectorDocument | None:
        if not self._client:
            return None
        try:
            points = await self._client.retrieve(
                collection_name=self.collection_name, ids=[doc_id]
            )
            if points:
                p = points[0]
                return VectorDocument(
                    id=str(p.id),
                    content=p.payload.get("content", ""),
                    metadata=p.payload.get("metadata", {}),
                    source=p.payload.get("source", ""),
                )
        except Exception:
            pass
        return None

    async def delete(self, doc_id: str) -> bool:
        if not self._client:
            return False
        try:
            await self._client.delete(
                collection_name=self.collection_name,
                points_selector=[doc_id],
            )
            return True
        except Exception:
            return False

    async def count(self) -> int:
        if not self._client:
            return 0
        info = await self._client.get_collection(self.collection_name)
        return info.points_count or 0
