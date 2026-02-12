"""Evaluation REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org

router = APIRouter(prefix="/evaluation", tags=["Evaluation"])


class RunEvalRequest(BaseModel):
    agent_ids: list[str]
    task_suite: str = "quick"
    epoch: int | None = None


@router.post("/run")
async def run_evaluation(
    body: RunEvalRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Run evaluation suite on agents."""
    from agentbreeding.evaluation.arena import EvalArena

    arena = EvalArena()
    run = await arena.evaluate(body.agent_ids, body.task_suite, body.epoch, org_id)

    return {
        "run_id": run.run_id,
        "agents_evaluated": len(run.fitness_scores),
        "tasks_per_agent": run.task_count,
        "total_cost_usd": run.total_cost_usd,
        "total_tokens": run.total_tokens,
        "fitness_scores": [
            {"agent_id": f.agent_id, "overall": f.overall, "breakdown": f.breakdown.model_dump()}
            for f in sorted(run.fitness_scores, key=lambda x: x.overall, reverse=True)
        ],
    }


@router.get("/leaderboard")
async def get_leaderboard(
    domain: str | None = None,
    limit: int = 20,
    org_id: str = Depends(get_current_org),
) -> list[dict[str, Any]]:
    """Get agent rankings by fitness."""
    from agentbreeding.evaluation.leaderboard import Leaderboard

    lb = Leaderboard()
    entries = await lb.get_rankings(domain=domain, org_id=org_id, limit=limit)
    return [
        {
            "rank": e.rank,
            "agent_id": e.agent_id,
            "agent_name": e.agent_name,
            "domain": e.domain,
            "generation": e.generation,
            "fitness_score": e.fitness_score,
        }
        for e in entries
    ]


@router.get("/tasks")
async def list_tasks(
    suite: str = "all",
) -> list[dict[str, Any]]:
    """List available evaluation tasks."""
    from agentbreeding.evaluation.task_loader import load_task_suite

    tasks = load_task_suite(suite)
    return [
        {
            "id": t.id,
            "domain": t.domain,
            "difficulty": t.difficulty.value,
            "description": t.description,
        }
        for t in tasks
    ]
