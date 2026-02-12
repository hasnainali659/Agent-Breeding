"""Tests for knowledge layer — vector store, ingestion, RAG, memory."""

import tempfile
from pathlib import Path

import pytest

from agentbreeding.core.memory import (
    LongTermMemory,
    MemoryManager,
    SharedMemory,
    ShortTermMemory,
)
from agentbreeding.knowledge.embeddings import _fallback_embed, cosine_similarity
from agentbreeding.knowledge.ingest import DocumentIngestor
from agentbreeding.knowledge.rag import RAGContext, RAGRetriever
from agentbreeding.knowledge.vector_store import VectorStore


# ─── Embedding Tests ──────────────────────────────────────────────────


class TestEmbeddings:
    def test_fallback_embed_returns_vector(self) -> None:
        vec = _fallback_embed("hello world")
        assert len(vec) == 256
        assert all(isinstance(v, float) for v in vec)

    def test_fallback_embed_deterministic(self) -> None:
        v1 = _fallback_embed("test phrase")
        v2 = _fallback_embed("test phrase")
        assert v1 == v2

    def test_fallback_embed_different_texts(self) -> None:
        v1 = _fallback_embed("hello world")
        v2 = _fallback_embed("completely different text about finance")
        # Should not be identical
        assert v1 != v2

    def test_cosine_similarity_identical(self) -> None:
        v = _fallback_embed("same text")
        sim = cosine_similarity(v, v)
        assert abs(sim - 1.0) < 0.001

    def test_cosine_similarity_different(self) -> None:
        v1 = _fallback_embed("cats and dogs are pets")
        v2 = _fallback_embed("quantum physics research paper")
        sim = cosine_similarity(v1, v2)
        assert sim < 0.95  # Should not be very similar

    def test_cosine_similarity_range(self) -> None:
        v1 = _fallback_embed("text one")
        v2 = _fallback_embed("text two")
        sim = cosine_similarity(v1, v2)
        assert -1.0 <= sim <= 1.0


# ─── Vector Store Tests ───────────────────────────────────────────────


class TestVectorStore:
    @pytest.mark.asyncio
    async def test_add_and_get(self) -> None:
        store = VectorStore(kb_id="test_kb")
        await store.initialize()

        doc = await store.add("doc1", "Hello world this is a test document")
        assert doc.id == "doc1"
        assert doc.kb_id == "test_kb"
        assert len(doc.embedding) > 0

        retrieved = await store.get("doc1")
        assert retrieved is not None
        assert retrieved.content == "Hello world this is a test document"

    @pytest.mark.asyncio
    async def test_search(self) -> None:
        store = VectorStore(kb_id="test_search")
        await store.initialize()

        await store.add("doc1", "How to reset your password in our application")
        await store.add("doc2", "Our pricing plans start at $29 per month")
        await store.add("doc3", "Guide to resetting login credentials and access")

        results = await store.search("password reset", top_k=3)
        assert len(results) >= 1
        # The password-related docs should rank higher
        top_content = results[0].document.content.lower()
        assert "reset" in top_content or "password" in top_content

    @pytest.mark.asyncio
    async def test_delete(self) -> None:
        store = VectorStore(kb_id="test_delete")
        await store.initialize()

        await store.add("doc1", "Temporary document")
        assert await store.count() == 1

        deleted = await store.delete("doc1")
        assert deleted is True
        assert await store.count() == 0

    @pytest.mark.asyncio
    async def test_add_batch(self) -> None:
        store = VectorStore(kb_id="test_batch")
        await store.initialize()

        docs = [
            {"id": f"batch_{i}", "content": f"Document number {i} about topic {i}"}
            for i in range(5)
        ]
        count = await store.add_batch(docs)
        assert count == 5
        assert await store.count() == 5

    @pytest.mark.asyncio
    async def test_count_empty(self) -> None:
        store = VectorStore(kb_id="test_empty")
        await store.initialize()
        assert await store.count() == 0


# ─── Document Ingestion Tests ─────────────────────────────────────────


class TestDocumentIngestion:
    @pytest.mark.asyncio
    async def test_ingest_txt(self) -> None:
        store = VectorStore(kb_id="test_ingest_txt")
        await store.initialize()
        ingestor = DocumentIngestor(store, chunk_size=200, chunk_overlap=50)

        with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", delete=False, encoding="utf-8") as f:
            f.write("This is a test document. " * 50)
            f.flush()
            result = await ingestor.ingest_file(f.name)

        assert result.success
        assert result.chunks_created > 0
        assert result.total_chars > 0

    @pytest.mark.asyncio
    async def test_ingest_csv(self) -> None:
        store = VectorStore(kb_id="test_ingest_csv")
        await store.initialize()
        ingestor = DocumentIngestor(store)

        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False, encoding="utf-8", newline="") as f:
            f.write("name,email,plan\n")
            f.write("Alice,alice@test.com,pro\n")
            f.write("Bob,bob@test.com,basic\n")
            f.flush()
            result = await ingestor.ingest_file(f.name)

        assert result.success
        assert result.chunks_created >= 1

    @pytest.mark.asyncio
    async def test_ingest_nonexistent(self) -> None:
        store = VectorStore(kb_id="test_ingest_err")
        await store.initialize()
        ingestor = DocumentIngestor(store)

        result = await ingestor.ingest_file("/nonexistent/file.txt")
        assert not result.success
        assert "not found" in result.error.lower()

    @pytest.mark.asyncio
    async def test_ingest_unsupported(self) -> None:
        store = VectorStore(kb_id="test_ingest_bad")
        await store.initialize()
        ingestor = DocumentIngestor(store)

        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            result = await ingestor.ingest_file(f.name)

        assert not result.success
        assert "Unsupported" in result.error

    @pytest.mark.asyncio
    async def test_ingest_text_direct(self) -> None:
        store = VectorStore(kb_id="test_ingest_direct")
        await store.initialize()
        ingestor = DocumentIngestor(store, chunk_size=100, chunk_overlap=20)

        text = "This is direct text input. " * 20
        result = await ingestor.ingest_text(text, source="user_input")

        assert result.success
        assert result.chunks_created >= 1

    def test_chunking(self) -> None:
        store = VectorStore(kb_id="test_chunk")
        ingestor = DocumentIngestor(store, chunk_size=100, chunk_overlap=20)

        text = "A" * 250
        chunks = ingestor._chunk_text(text)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert len(chunk) <= 110  # Some tolerance for boundary adjustment


# ─── RAG Retriever Tests ──────────────────────────────────────────────


class TestRAGRetriever:
    @pytest.mark.asyncio
    async def test_retrieve_from_store(self) -> None:
        store = VectorStore(kb_id="test_rag")
        await store.initialize()
        await store.add("d1", "Our product costs $99 per month for the pro plan")
        await store.add("d2", "Contact support at help@company.com for assistance")

        retriever = RAGRetriever({"test_rag": store})
        results = await retriever.retrieve("what is the pricing?", top_k=2, min_score=0.0)

        assert len(results) >= 1
        assert isinstance(results[0], RAGContext)
        assert results[0].score > 0

    @pytest.mark.asyncio
    async def test_build_context_prompt(self) -> None:
        retriever = RAGRetriever()
        contexts = [
            RAGContext(content="Price is $99/month", source="pricing.md", score=0.9),
            RAGContext(content="We offer 24/7 support", source="support.md", score=0.7),
        ]
        prompt = retriever.build_context_prompt(contexts)
        assert "RELEVANT CONTEXT" in prompt
        assert "$99" in prompt
        assert "24/7" in prompt

    @pytest.mark.asyncio
    async def test_empty_retrieval(self) -> None:
        retriever = RAGRetriever()
        results = await retriever.retrieve("anything")
        assert results == []


# ─── Short-Term Memory Tests ─────────────────────────────────────────


class TestShortTermMemory:
    def test_set_and_get(self) -> None:
        mem = ShortTermMemory()
        mem.set("user_name", "Alice")
        assert mem.get("user_name") == "Alice"

    def test_get_default(self) -> None:
        mem = ShortTermMemory()
        assert mem.get("nonexistent", "default") == "default"

    def test_max_items(self) -> None:
        mem = ShortTermMemory(max_items=3)
        mem.set("a", 1)
        mem.set("b", 2)
        mem.set("c", 3)
        mem.set("d", 4)  # Should evict 'a'
        assert not mem.has("a")
        assert mem.has("d")
        assert mem.size == 3

    def test_clear(self) -> None:
        mem = ShortTermMemory()
        mem.set("x", 1)
        mem.clear()
        assert mem.size == 0


# ─── Long-Term Memory Tests ──────────────────────────────────────────


class TestLongTermMemory:
    @pytest.mark.asyncio
    async def test_remember_and_recall(self) -> None:
        mem = LongTermMemory(agent_id="test-agent")
        await mem.remember("Customer prefers email communication", memory_type="insight")
        await mem.remember("Closed deal with ACME Corp", memory_type="interaction")

        results = await mem.recall("email")
        assert len(results) >= 1
        assert "email" in results[0].content.lower()

    @pytest.mark.asyncio
    async def test_get_recent(self) -> None:
        mem = LongTermMemory(agent_id="test-agent")
        for i in range(5):
            await mem.remember(f"Memory entry {i}")

        recent = await mem.get_recent(3)
        assert len(recent) == 3
        assert "4" in recent[0].content  # Most recent first


# ─── Shared Memory Tests ─────────────────────────────────────────────


class TestSharedMemory:
    @pytest.mark.asyncio
    async def test_write_and_read(self) -> None:
        mem = SharedMemory(org_id="test-org")
        await mem.write("Handoff context: customer wants refund", "sales-agent", "handoff", "support-agent")
        await mem.write("General update: new pricing launched", "admin", "message")

        all_entries = await mem.read()
        assert len(all_entries) == 2

    @pytest.mark.asyncio
    async def test_read_handoffs(self) -> None:
        mem = SharedMemory(org_id="test-org")
        await mem.write("Handoff to support", "sales", "handoff", "support")
        await mem.write("General broadcast", "admin", "message")

        handoffs = await mem.read_handoffs("support")
        assert len(handoffs) == 1
        assert "Handoff" in handoffs[0].content

    @pytest.mark.asyncio
    async def test_filter_by_agent(self) -> None:
        mem = SharedMemory()
        await mem.write("For agent A", "admin", "message", "agent-a")
        await mem.write("For agent B", "admin", "message", "agent-b")

        a_msgs = await mem.read(agent_id="agent-a")
        assert len(a_msgs) == 1


# ─── Memory Manager Tests ────────────────────────────────────────────


class TestMemoryManager:
    def test_initialization(self) -> None:
        manager = MemoryManager(agent_id="test", org_id="org1")
        assert isinstance(manager.short_term, ShortTermMemory)
        assert isinstance(manager.long_term, LongTermMemory)
        assert isinstance(manager.shared, SharedMemory)
