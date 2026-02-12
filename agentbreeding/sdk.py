"""agentbreeding Python SDK — client for the REST API.

Usage:
    from agentbreeding.sdk import AgentBreeding

    ab = AgentBreeding(api_key="ab_...", base_url="http://localhost:8000")
    agent = ab.agents.create(genome={...})
    response = ab.agents.chat(agent["agent_id"], "Hello!")
"""

from __future__ import annotations

from typing import Any

import httpx


class _BaseResource:
    """Base class for SDK resource groups."""

    def __init__(self, client: httpx.AsyncClient):
        self._client = client

    async def _get(self, path: str, **params: Any) -> Any:
        resp = await self._client.get(path, params={k: v for k, v in params.items() if v is not None})
        resp.raise_for_status()
        return resp.json()

    async def _post(self, path: str, json: Any = None, **params: Any) -> Any:
        resp = await self._client.post(path, json=json, params=params)
        resp.raise_for_status()
        return resp.json()

    async def _put(self, path: str, json: Any = None) -> Any:
        resp = await self._client.put(path, json=json)
        resp.raise_for_status()
        return resp.json()

    async def _delete(self, path: str) -> Any:
        resp = await self._client.delete(path)
        resp.raise_for_status()
        return resp.json()


class AgentsResource(_BaseResource):
    """Agent management endpoints."""

    async def create(self, genome: dict[str, Any]) -> dict[str, Any]:
        return await self._post("/v1/agents", json={"genome": genome})

    async def list(self, domain: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        return await self._get("/v1/agents", domain=domain, status=status)

    async def get(self, agent_id: str) -> dict[str, Any]:
        return await self._get(f"/v1/agents/{agent_id}")

    async def update(self, agent_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        return await self._put(f"/v1/agents/{agent_id}", json=updates)

    async def delete(self, agent_id: str) -> dict[str, Any]:
        return await self._delete(f"/v1/agents/{agent_id}")

    async def chat(self, agent_id: str, message: str, context: dict[str, str] | None = None) -> dict[str, Any]:
        return await self._post(f"/v1/agents/{agent_id}/chat", json={"message": message, "context": context})

    async def execute(self, agent_id: str, task: str, context: dict[str, str] | None = None) -> dict[str, Any]:
        return await self._post(f"/v1/agents/{agent_id}/execute", json={"task": task, "context": context})

    async def lineage(self, agent_id: str) -> dict[str, Any]:
        return await self._get(f"/v1/agents/{agent_id}/lineage")


class BreedingResource(_BaseResource):
    """Breeding endpoints."""

    async def crossover(
        self,
        parent_a: str,
        parent_b: str,
        strategy: str = "dominant",
        dominance_weight: float = 0.6,
        mutation_rate: float = 0.15,
    ) -> dict[str, Any]:
        return await self._post("/v1/breeding/crossover", json={
            "parent_a_id": parent_a,
            "parent_b_id": parent_b,
            "strategy": strategy,
            "dominance_weight": dominance_weight,
            "mutation_rate": mutation_rate,
        })

    async def mutate(self, parent_id: str, mutation_rate: float = 0.15) -> dict[str, Any]:
        return await self._post("/v1/breeding/mutation", json={
            "parent_id": parent_id,
            "mutation_rate": mutation_rate,
        })

    async def fuse(self, parent_ids: list[str], weights: list[float]) -> dict[str, Any]:
        return await self._post("/v1/breeding/fusion", json={
            "parent_ids": parent_ids,
            "weights": weights,
        })

    async def compatibility(self, agent_a: str, agent_b: str) -> dict[str, Any]:
        return await self._get("/v1/breeding/compatibility", agent_a=agent_a, agent_b=agent_b)


class EvaluationResource(_BaseResource):
    """Evaluation endpoints."""

    async def run(self, agent_ids: list[str], task_suite: str = "quick") -> dict[str, Any]:
        return await self._post("/v1/evaluation/run", json={
            "agent_ids": agent_ids,
            "task_suite": task_suite,
        })

    async def leaderboard(self, domain: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return await self._get("/v1/evaluation/leaderboard", domain=domain, limit=limit)

    async def tasks(self, suite: str = "all") -> list[dict[str, Any]]:
        return await self._get("/v1/evaluation/tasks", suite=suite)


class EvolutionResource(_BaseResource):
    """Evolution endpoints."""

    async def run_epoch(self, epochs: int = 1, **kwargs: Any) -> dict[str, Any]:
        return await self._post("/v1/evolution/epoch", json={"epochs": epochs, **kwargs})

    async def population(self, domain: str | None = None) -> dict[str, Any]:
        return await self._get("/v1/evolution/population", domain=domain)


class KnowledgeResource(_BaseResource):
    """Knowledge base endpoints."""

    async def create(self, kb_id: str, kb_type: str = "vector") -> dict[str, Any]:
        return await self._post("/v1/knowledge", json={"kb_id": kb_id, "kb_type": kb_type})

    async def list(self) -> list[dict[str, Any]]:
        return await self._get("/v1/knowledge")

    async def ingest(self, kb_id: str, text: str, source: str = "sdk") -> dict[str, Any]:
        return await self._post(f"/v1/knowledge/{kb_id}/ingest", json={"text": text, "source": source})

    async def search(self, kb_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return await self._post(f"/v1/knowledge/{kb_id}/search", json={"query": query, "top_k": top_k})


class AgentBreeding:
    """agentbreeding Python SDK client.

    Usage:
        ab = AgentBreeding(api_key="ab_...", base_url="http://localhost:8000")

        # Create agent
        agent = await ab.agents.create(genome={"identity": {"name": "My Agent"}})

        # Chat
        response = await ab.agents.chat(agent["agent_id"], "Hello!")

        # Breed
        hybrid = await ab.breeding.crossover(agent_a_id, agent_b_id)
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "http://localhost:8000",
        timeout: float = 60.0,
    ):
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"X-API-Key": api_key},
            timeout=timeout,
        )
        self.agents = AgentsResource(self._client)
        self.breeding = BreedingResource(self._client)
        self.evaluation = EvaluationResource(self._client)
        self.evolution = EvolutionResource(self._client)
        self.knowledge = KnowledgeResource(self._client)

    async def health(self) -> dict[str, str]:
        """Check API health."""
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        """Close the HTTP client."""
        await self._client.aclose()

    async def __aenter__(self) -> AgentBreeding:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()
