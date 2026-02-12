"""MongoDB database connection and repository layer.

Provides async access to all database collections via Motor (async PyMongo).
Designed for multi-tenancy: all queries are scoped by org_id.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo import ASCENDING, DESCENDING

from agentbreeding.core.config import get_settings


class Database:
    """Async MongoDB connection manager."""

    _client: AsyncIOMotorClient | None = None
    _db: AsyncIOMotorDatabase | None = None

    @classmethod
    def connect(cls, uri: str | None = None, database: str | None = None) -> None:
        """Initialize the MongoDB connection."""
        settings = get_settings()
        cls._client = AsyncIOMotorClient(uri or settings.mongodb_uri)
        cls._db = cls._client[database or settings.mongodb_database]

    @classmethod
    def get_db(cls) -> AsyncIOMotorDatabase:
        """Get the database instance, connecting if needed."""
        if cls._db is None:
            cls.connect()
        assert cls._db is not None
        return cls._db

    @classmethod
    async def close(cls) -> None:
        """Close the database connection."""
        if cls._client:
            cls._client.close()
            cls._client = None
            cls._db = None

    @classmethod
    async def ensure_indexes(cls) -> None:
        """Create required indexes for all collections."""
        db = cls.get_db()

        # Agent genomes
        agents = db.agent_genomes
        await agents.create_index([("identity.agent_id", ASCENDING)], unique=True)
        await agents.create_index([("org_id", ASCENDING)])
        await agents.create_index([("identity.domain", ASCENDING)])
        await agents.create_index([("status", ASCENDING)])
        await agents.create_index([("identity.tags", ASCENDING)])
        await agents.create_index([("fitness_score", DESCENDING)])
        await agents.create_index([
            ("identity.name", "text"),
            ("identity.description", "text"),
            ("identity.tags", "text"),
        ])

        # Breeding history
        breeding = db.breeding_history
        await breeding.create_index([("org_id", ASCENDING)])
        await breeding.create_index([("offspring_id", ASCENDING)])
        await breeding.create_index([("parent_ids", ASCENDING)])
        await breeding.create_index([("bred_at", DESCENDING)])

        # Eval results
        evals = db.eval_results
        await evals.create_index([("org_id", ASCENDING)])
        await evals.create_index([("agent_id", ASCENDING)])
        await evals.create_index([("epoch", ASCENDING)])
        await evals.create_index([("fitness_score", DESCENDING)])

        # Evolution epochs
        epochs = db.evolution_epochs
        await epochs.create_index([("org_id", ASCENDING)])
        await epochs.create_index([("epoch_number", ASCENDING)])


# ─── Repository: Agent Genomes ─────────────────────────────────────────

class AgentRepository:
    """Data access layer for agent genomes in MongoDB."""

    def __init__(self, db: AsyncIOMotorDatabase | None = None):
        self._db = db or Database.get_db()
        self._collection = self._db.agent_genomes

    async def insert(self, agent_data: dict[str, Any]) -> str:
        """Insert a new agent genome. Returns the agent_id."""
        agent_data["_id"] = agent_data["identity"]["agent_id"]
        agent_data["created_at"] = datetime.now(timezone.utc).isoformat()
        agent_data["updated_at"] = agent_data["created_at"]
        await self._collection.insert_one(agent_data)
        return agent_data["_id"]

    async def get(self, agent_id: str) -> dict[str, Any] | None:
        """Get an agent genome by ID."""
        return await self._collection.find_one({"_id": agent_id})

    async def update(self, agent_id: str, updates: dict[str, Any]) -> bool:
        """Update specific fields of an agent genome."""
        updates["updated_at"] = datetime.now(timezone.utc).isoformat()
        result = await self._collection.update_one(
            {"_id": agent_id},
            {"$set": updates},
        )
        return result.modified_count > 0

    async def delete(self, agent_id: str) -> bool:
        """Delete an agent genome."""
        result = await self._collection.delete_one({"_id": agent_id})
        return result.deleted_count > 0

    async def list(
        self,
        org_id: str | None = None,
        domain: str | None = None,
        status: str | None = None,
        tags: list[str] | None = None,
        skip: int = 0,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List agent genomes with optional filters."""
        query: dict[str, Any] = {}
        if org_id:
            query["org_id"] = org_id
        if domain:
            query["identity.domain"] = domain
        if status:
            query["status"] = status
        if tags:
            query["identity.tags"] = {"$all": tags}

        cursor = (
            self._collection.find(query)
            .sort("updated_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def search(self, query_text: str, org_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Full-text search across agent names, descriptions, and tags."""
        search_query: dict[str, Any] = {"$text": {"$search": query_text}}
        if org_id:
            search_query["org_id"] = org_id

        cursor = (
            self._collection.find(
                search_query,
                {"score": {"$meta": "textScore"}},
            )
            .sort([("score", {"$meta": "textScore"})])
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def count(self, org_id: str | None = None, status: str | None = None) -> int:
        """Count agents with optional filters."""
        query: dict[str, Any] = {}
        if org_id:
            query["org_id"] = org_id
        if status:
            query["status"] = status
        return await self._collection.count_documents(query)


# ─── Repository: Breeding History ────────────────────────────────────

class BreedingRepository:
    """Data access layer for breeding history records."""

    def __init__(self, db: AsyncIOMotorDatabase | None = None):
        self._db = db or Database.get_db()
        self._collection = self._db.breeding_history

    async def insert(self, record: dict[str, Any]) -> str:
        """Insert a breeding history record."""
        result = await self._collection.insert_one(record)
        return str(result.inserted_id)

    async def get_by_offspring(self, offspring_id: str) -> dict[str, Any] | None:
        """Get breeding record for a specific offspring."""
        return await self._collection.find_one({"offspring_id": offspring_id})

    async def get_by_parent(self, parent_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Get all breeding records where this agent was a parent."""
        cursor = (
            self._collection.find({"parent_ids": parent_id})
            .sort("bred_at", DESCENDING)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    async def list(
        self, org_id: str | None = None, skip: int = 0, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List breeding history."""
        query: dict[str, Any] = {}
        if org_id:
            query["org_id"] = org_id

        cursor = (
            self._collection.find(query)
            .sort("bred_at", DESCENDING)
            .skip(skip)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)


# ─── Repository: Evaluation Results ─────────────────────────────────

class EvalRepository:
    """Data access layer for evaluation results and fitness scores."""

    def __init__(self, db: AsyncIOMotorDatabase | None = None):
        self._db = db or Database.get_db()
        self._collection = self._db.eval_results

    async def insert(self, result: dict[str, Any]) -> str:
        """Insert an evaluation result."""
        res = await self._collection.insert_one(result)
        return str(res.inserted_id)

    async def get_latest(self, agent_id: str) -> dict[str, Any] | None:
        """Get the most recent evaluation result for an agent."""
        return await self._collection.find_one(
            {"agent_id": agent_id},
            sort=[("evaluated_at", DESCENDING)],
        )

    async def get_by_epoch(self, epoch: int, org_id: str | None = None) -> list[dict[str, Any]]:
        """Get all evaluation results for a specific epoch."""
        query: dict[str, Any] = {"epoch": epoch}
        if org_id:
            query["org_id"] = org_id

        cursor = self._collection.find(query).sort("fitness_score", DESCENDING)
        return await cursor.to_list(length=100)

    async def get_leaderboard(
        self,
        domain: str | None = None,
        org_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get top agents by fitness score."""
        pipeline: list[dict[str, Any]] = []

        # Match stage
        match: dict[str, Any] = {}
        if org_id:
            match["org_id"] = org_id
        if domain:
            match["domain"] = domain
        if match:
            pipeline.append({"$match": match})

        # Sort by latest, group by agent, take best score
        pipeline.extend([
            {"$sort": {"evaluated_at": -1}},
            {
                "$group": {
                    "_id": "$agent_id",
                    "fitness_score": {"$first": "$fitness_score"},
                    "breakdown": {"$first": "$breakdown"},
                    "evaluated_at": {"$first": "$evaluated_at"},
                }
            },
            {"$sort": {"fitness_score": -1}},
            {"$limit": limit},
        ])

        cursor = self._collection.aggregate(pipeline)
        return await cursor.to_list(length=limit)
