"""Structured Knowledge Base — MongoDB-backed queryable data store.

For CRM data, inventory, financial records, and other structured data
that agents need to query.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agentbreeding.core.database import Database
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.knowledge.structured")


class StructuredStore:
    """MongoDB-backed structured knowledge base.

    Stores key-value documents that agents can query and update.
    Each knowledge base is a separate MongoDB collection.
    """

    def __init__(self, kb_id: str):
        self.kb_id = kb_id
        self._collection_name = f"kb_{kb_id}"

    @property
    def _collection(self):  # type: ignore[no-untyped-def]
        db = Database.get_db()
        return db[self._collection_name]

    async def insert(self, doc_id: str, data: dict[str, Any]) -> str:
        """Insert a document into the knowledge base."""
        doc = {
            "_id": doc_id,
            "data": data,
            "kb_id": self.kb_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        await self._collection.insert_one(doc)
        return doc_id

    async def get(self, doc_id: str) -> dict[str, Any] | None:
        """Get a document by ID."""
        doc = await self._collection.find_one({"_id": doc_id})
        if doc:
            return doc.get("data", {})
        return None

    async def update(self, doc_id: str, data: dict[str, Any]) -> bool:
        """Update a document's data."""
        result = await self._collection.update_one(
            {"_id": doc_id},
            {"$set": {"data": data, "updated_at": datetime.now(timezone.utc).isoformat()}},
        )
        return result.modified_count > 0

    async def delete(self, doc_id: str) -> bool:
        """Delete a document."""
        result = await self._collection.delete_one({"_id": doc_id})
        return result.deleted_count > 0

    async def query(
        self,
        filters: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Query documents with optional filters.

        Filters are applied to the 'data' field using dot notation.
        E.g., {"data.status": "active"} or {"data.amount": {"$gt": 100}}.
        """
        query: dict[str, Any] = {"kb_id": self.kb_id}
        if filters:
            for key, value in filters.items():
                if not key.startswith("data."):
                    key = f"data.{key}"
                query[key] = value

        cursor = self._collection.find(query).limit(limit)
        results: list[dict[str, Any]] = []
        async for doc in cursor:
            results.append({
                "id": doc["_id"],
                "data": doc.get("data", {}),
            })
        return results

    async def count(self) -> int:
        """Count documents in this knowledge base."""
        return await self._collection.count_documents({"kb_id": self.kb_id})

    async def search_text(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Simple text search across all data fields."""
        cursor = (
            self._collection.find(
                {"kb_id": self.kb_id, "$text": {"$search": query}},
                {"score": {"$meta": "textScore"}},
            )
            .sort([("score", {"$meta": "textScore"})])
            .limit(limit)
        )
        results: list[dict[str, Any]] = []
        async for doc in cursor:
            results.append({"id": doc["_id"], "data": doc.get("data", {})})
        return results
