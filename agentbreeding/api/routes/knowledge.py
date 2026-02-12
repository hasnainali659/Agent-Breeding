"""Knowledge REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org

router = APIRouter(prefix="/knowledge", tags=["Knowledge"])

# In-memory store registry for the API (production would use DB)
_stores: dict[str, Any] = {}


class CreateKBRequest(BaseModel):
    kb_id: str
    kb_type: str = "vector"
    embedding_model: str = "text-embedding-3-small"


class IngestTextRequest(BaseModel):
    text: str
    source: str = "api_input"
    metadata: dict[str, Any] | None = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5


@router.post("", status_code=201)
async def create_knowledge_base(
    body: CreateKBRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, str]:
    """Create a new knowledge base."""
    from agentbreeding.knowledge.vector_store import VectorStore

    store = VectorStore(kb_id=body.kb_id, embedding_model=body.embedding_model)
    await store.initialize()
    _stores[body.kb_id] = store
    return {"kb_id": body.kb_id, "type": body.kb_type, "status": "created"}


@router.get("")
async def list_knowledge_bases(
    org_id: str = Depends(get_current_org),
) -> list[dict[str, Any]]:
    """List knowledge bases."""
    return [{"kb_id": kid, "type": "vector"} for kid in _stores.keys()]


@router.post("/{kb_id}/ingest")
async def ingest_text(
    kb_id: str,
    body: IngestTextRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Ingest text into a knowledge base."""
    from agentbreeding.knowledge.ingest import DocumentIngestor

    store = _stores.get(kb_id)
    if not store:
        raise HTTPException(404, f"Knowledge base not found: {kb_id}")

    ingestor = DocumentIngestor(store)
    result = await ingestor.ingest_text(body.text, body.source, body.metadata)
    return {
        "kb_id": kb_id,
        "chunks_created": result.chunks_created,
        "total_chars": result.total_chars,
        "success": result.success,
    }


@router.post("/{kb_id}/search")
async def search_knowledge(
    kb_id: str,
    body: SearchRequest,
    org_id: str = Depends(get_current_org),
) -> list[dict[str, Any]]:
    """Search a knowledge base."""
    store = _stores.get(kb_id)
    if not store:
        raise HTTPException(404, f"Knowledge base not found: {kb_id}")

    results = await store.search(body.query, body.top_k)
    return [
        {
            "doc_id": r.document.id,
            "content": r.document.content[:500],
            "score": round(r.score, 3),
            "source": r.document.source,
        }
        for r in results
    ]
