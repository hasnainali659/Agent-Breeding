"""Evolution REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org

router = APIRouter(prefix="/evolution", tags=["Evolution"])


class EpochRequest(BaseModel):
    epochs: int = 1
    offspring_per_epoch: int = 5
    selection_method: str = "tournament"
    task_suite: str = "quick"
    mutation_rate: float = 0.15
    domain: str | None = None


@router.post("/epoch")
async def run_epoch(
    body: EpochRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Trigger one or more evolution epochs."""
    from agentbreeding.evolution.epoch import EpochConfig, EpochManager

    config = EpochConfig(
        offspring_per_epoch=body.offspring_per_epoch,
        selection_method=body.selection_method,
        task_suite=body.task_suite,
        base_mutation_rate=body.mutation_rate,
    )
    manager = EpochManager()
    results = await manager.run_epochs(body.epochs, config, org_id, body.domain)

    return {
        "epochs_completed": len(results),
        "results": [
            {
                "epoch": r.epoch_number,
                "offspring_bred": r.offspring_bred,
                "best_fitness": r.best_fitness,
                "avg_fitness": r.avg_fitness,
                "diversity": r.diversity_score,
                "promoted": len(r.promoted),
                "retired": len(r.retired),
            }
            for r in results
        ],
    }


@router.get("/population")
async def get_population(
    domain: str | None = None,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Get current population stats."""
    from agentbreeding.evolution.population import PopulationManager

    pop = PopulationManager()
    stats = await pop.get_stats(org_id, domain)
    return {
        "active": stats.active,
        "archived": stats.archived,
        "retired": stats.retired,
        "total": stats.total,
        "avg_fitness": round(stats.avg_fitness, 3),
        "best_fitness": round(stats.best_fitness, 3),
        "best_agent_id": stats.best_agent_id,
        "avg_generation": round(stats.avg_generation, 1),
    }
