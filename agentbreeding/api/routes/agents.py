"""Agent REST API routes — CRUD, chat, lineage."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org
from agentbreeding.core.registry import AgentNotFoundError, AgentRegistry
from agentbreeding.core.runtime import AgentRuntime
from agentbreeding.utils.yaml_loader import genome_to_dict

router = APIRouter(prefix="/agents", tags=["Agents"])


class CreateAgentRequest(BaseModel):
    genome: dict[str, Any]


class ChatRequest(BaseModel):
    message: str
    context: dict[str, str] | None = None


class ExecuteRequest(BaseModel):
    task: str
    context: dict[str, str] | None = None


@router.post("", status_code=201)
async def create_agent(
    body: CreateAgentRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Create a new agent from genome data."""
    registry = AgentRegistry()
    agent = await registry.create_from_dict(body.genome, org_id=org_id)
    return {"agent_id": agent.identity.agent_id, "name": agent.identity.name, "status": "created"}


@router.get("")
async def list_agents(
    domain: str | None = None,
    status: str | None = None,
    skip: int = 0,
    limit: int = 50,
    org_id: str = Depends(get_current_org),
) -> list[dict[str, Any]]:
    """List agents with optional filters."""
    registry = AgentRegistry()
    agents = await registry.list(org_id=org_id, domain=domain, status=status, skip=skip, limit=limit)
    return [
        {
            "agent_id": a.identity.agent_id,
            "name": a.identity.name,
            "domain": a.identity.domain.value,
            "generation": a.versioning.generation,
            "status": a.status.value,
            "fitness_score": a.fitness_score,
        }
        for a in agents
    ]


@router.get("/{agent_id}")
async def get_agent(
    agent_id: str,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Get full agent details."""
    registry = AgentRegistry()
    try:
        agent = await registry.get(agent_id)
    except AgentNotFoundError:
        raise HTTPException(404, "Agent not found")
    return genome_to_dict(agent)


@router.put("/{agent_id}")
async def update_agent(
    agent_id: str,
    updates: dict[str, Any],
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Update agent fields."""
    registry = AgentRegistry()
    try:
        agent = await registry.update(agent_id, updates)
    except AgentNotFoundError:
        raise HTTPException(404, "Agent not found")
    return {"agent_id": agent.identity.agent_id, "status": "updated"}


@router.delete("/{agent_id}")
async def delete_agent(
    agent_id: str,
    org_id: str = Depends(get_current_org),
) -> dict[str, str]:
    """Delete an agent."""
    registry = AgentRegistry()
    deleted = await registry.delete(agent_id)
    if not deleted:
        raise HTTPException(404, "Agent not found")
    return {"status": "deleted", "agent_id": agent_id}


@router.post("/{agent_id}/chat")
async def chat_with_agent(
    agent_id: str,
    body: ChatRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Chat with an agent (single turn)."""
    registry = AgentRegistry()
    runtime = AgentRuntime()
    try:
        agent = await registry.get(agent_id)
    except AgentNotFoundError:
        raise HTTPException(404, "Agent not found")

    response = await runtime.execute(agent, body.message, body.context)
    return {
        "agent_id": agent_id,
        "response": response.content,
        "model": response.model,
        "tokens": response.tokens_total,
        "cost_usd": response.cost_usd,
        "latency_ms": response.latency_ms,
    }


@router.post("/{agent_id}/execute")
async def execute_task(
    agent_id: str,
    body: ExecuteRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Execute a one-shot task with an agent."""
    registry = AgentRegistry()
    runtime = AgentRuntime()
    try:
        agent = await registry.get(agent_id)
    except AgentNotFoundError:
        raise HTTPException(404, "Agent not found")

    response = await runtime.execute(agent, body.task, body.context)
    return {
        "agent_id": agent_id,
        "response": response.content,
        "model": response.model,
        "tokens": response.tokens_total,
        "cost_usd": response.cost_usd,
        "tool_calls": [
            {"tool_id": tc.tool_id, "success": tc.success}
            for tc in response.tool_calls
        ],
    }


@router.get("/{agent_id}/lineage")
async def get_lineage(
    agent_id: str,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Get agent family tree."""
    from agentbreeding.core.lineage_tracker import LineageTracker

    tracker = LineageTracker()
    tree = await tracker.build_tree(agent_id)
    return {
        "root_agent_id": tree.root_agent_id,
        "total_agents": tree.total_agents,
        "max_generation": tree.max_generation,
        "nodes": {
            aid: {
                "name": n.name,
                "generation": n.generation,
                "parent_ids": n.parent_ids,
                "children_ids": n.children_ids,
                "fitness_score": n.fitness_score,
                "status": n.status,
            }
            for aid, n in tree.nodes.items()
        },
    }
