"""Breeding REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org
from agentbreeding.breeding.engine import BreedingEngine, BreedingError, IncompatibleParentsError

router = APIRouter(prefix="/breeding", tags=["Breeding"])


class CrossoverRequest(BaseModel):
    parent_a_id: str
    parent_b_id: str
    strategy: str = "dominant"
    dominant_parent: str | None = None
    dominance_weight: float = 0.6
    mutation_rate: float = 0.15
    mutation_seed: int | None = None


class MutationRequest(BaseModel):
    parent_id: str
    mutation_rate: float = 0.15
    mutation_seed: int | None = None


class FusionRequest(BaseModel):
    parent_ids: list[str]
    weights: list[float]
    mutation_rate: float = 0.10
    mutation_seed: int | None = None


class DirectedRequest(BaseModel):
    parent_a_id: str
    parent_b_id: str
    trait_map: dict[str, str]
    mutation_rate: float = 0.0
    mutation_seed: int | None = None


@router.post("/crossover", status_code=201)
async def crossover(
    body: CrossoverRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Breed two agents via crossover."""
    from agentbreeding.models.breeding import BreedingStrategy, CrossoverConfig

    config = CrossoverConfig(
        parent_a_id=body.parent_a_id,
        parent_b_id=body.parent_b_id,
        strategy=BreedingStrategy(body.strategy),
        dominant_parent=body.dominant_parent,
        dominance_weight=body.dominance_weight,
        mutation_rate=body.mutation_rate,
        mutation_seed=body.mutation_seed,
    )
    engine = BreedingEngine()
    try:
        offspring, result = await engine.crossover(config, org_id)
    except IncompatibleParentsError as e:
        raise HTTPException(400, f"Incompatible parents: {e.reasons}")
    except Exception as e:
        raise HTTPException(500, str(e))

    return {
        "offspring_id": offspring.identity.agent_id,
        "name": offspring.identity.name,
        "generation": offspring.versioning.generation,
        "method": result.method,
        "mutations": len(result.mutations_applied),
        "conflicts": result.conflicts_detected,
    }


@router.post("/mutation", status_code=201)
async def mutation(
    body: MutationRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Create a mutant variant from one agent."""
    from agentbreeding.models.breeding import MutationConfig

    config = MutationConfig(
        parent_id=body.parent_id,
        mutation_rate=body.mutation_rate,
        mutation_seed=body.mutation_seed,
    )
    engine = BreedingEngine()
    try:
        offspring, result = await engine.mutate(config, org_id)
    except BreedingError as e:
        raise HTTPException(400, str(e))

    return {
        "offspring_id": offspring.identity.agent_id,
        "name": offspring.identity.name,
        "generation": offspring.versioning.generation,
        "mutations": [
            {"type": m.type.value, "detail": m.detail}
            for m in result.mutations_applied
        ],
    }


@router.post("/fusion", status_code=201)
async def fusion(
    body: FusionRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Fuse 3+ agents into one."""
    from agentbreeding.models.breeding import FusionConfig

    config = FusionConfig(
        parent_ids=body.parent_ids,
        weights=body.weights,
        mutation_rate=body.mutation_rate,
        mutation_seed=body.mutation_seed,
    )
    engine = BreedingEngine()
    try:
        offspring, result = await engine.fuse(config, org_id)
    except BreedingError as e:
        raise HTTPException(400, str(e))

    return {
        "offspring_id": offspring.identity.agent_id,
        "name": offspring.identity.name,
        "generation": offspring.versioning.generation,
        "parent_count": len(result.parent_ids),
    }


@router.post("/directed", status_code=201)
async def directed(
    body: DirectedRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Human-directed breeding with trait mapping."""
    from agentbreeding.models.breeding import DirectedConfig

    config = DirectedConfig(
        parent_a_id=body.parent_a_id,
        parent_b_id=body.parent_b_id,
        trait_map=body.trait_map,
        mutation_rate=body.mutation_rate,
        mutation_seed=body.mutation_seed,
    )
    engine = BreedingEngine()
    try:
        offspring, result = await engine.directed(config, org_id)
    except BreedingError as e:
        raise HTTPException(400, str(e))

    return {
        "offspring_id": offspring.identity.agent_id,
        "name": offspring.identity.name,
        "generation": offspring.versioning.generation,
    }


@router.get("/compatibility")
async def check_compatibility(
    agent_a: str,
    agent_b: str,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Check breeding compatibility between two agents."""
    from agentbreeding.core.registry import AgentRegistry
    from agentbreeding.utils.validators import check_breeding_compatibility

    registry = AgentRegistry()
    try:
        a = await registry.get(agent_a)
        b = await registry.get(agent_b)
    except Exception:
        raise HTTPException(404, "One or both agents not found")

    result = check_breeding_compatibility(a, b)
    return {"compatible": result.compatible, "reasons": result.reasons}
