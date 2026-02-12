"""Breeding Engine — top-level orchestrator for all breeding operations.

Validates compatibility, delegates to the appropriate breeder, persists
results, and updates lineage tracking.
"""

from __future__ import annotations

from agentbreeding.breeding.crossover import CrossoverBreeder
from agentbreeding.breeding.directed import DirectedBreeder
from agentbreeding.breeding.fusion import FusionBreeder
from agentbreeding.breeding.mutation import MutationBreeder
from agentbreeding.core.database import AgentRepository, BreedingRepository, Database
from agentbreeding.core.registry import AgentNotFoundError, AgentRegistry
from agentbreeding.models.breeding import (
    BreedingResult,
    CrossoverConfig,
    DirectedConfig,
    FusionConfig,
    MutationConfig,
)
from agentbreeding.models.genome import AgentGenome, AgentStatus
from agentbreeding.utils.validators import check_breeding_compatibility
from agentbreeding.utils.yaml_loader import genome_to_dict


class BreedingError(Exception):
    """Raised when a breeding operation fails."""
    pass


class IncompatibleParentsError(BreedingError):
    """Raised when parents are not compatible for breeding."""

    def __init__(self, reasons: list[str]):
        self.reasons = reasons
        super().__init__(f"Incompatible parents: {'; '.join(reasons)}")


class BreedingEngine:
    """Top-level breeding orchestrator.

    Handles validation, delegates to breeders, persists results.
    """

    def __init__(
        self,
        registry: AgentRegistry | None = None,
        breeding_repo: BreedingRepository | None = None,
    ):
        self._registry = registry or AgentRegistry()
        self._breeding_repo = breeding_repo or BreedingRepository()
        self._crossover = CrossoverBreeder()
        self._mutation = MutationBreeder()
        self._fusion = FusionBreeder()
        self._directed = DirectedBreeder()

    async def crossover(
        self,
        config: CrossoverConfig,
        org_id: str | None = None,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Breed two agents via crossover.

        Args:
            config: Crossover configuration.
            org_id: Organization ID for the offspring.

        Returns:
            Tuple of (offspring genome, breeding result).

        Raises:
            AgentNotFoundError: If a parent doesn't exist.
            IncompatibleParentsError: If parents can't breed.
        """
        parent_a = await self._registry.get(config.parent_a_id)
        parent_b = await self._registry.get(config.parent_b_id)

        # Validate compatibility
        compat = check_breeding_compatibility(parent_a, parent_b)
        if not compat:
            raise IncompatibleParentsError(compat.reasons)

        # Breed
        offspring, result = await self._crossover.breed(parent_a, parent_b, config)
        result.org_id = org_id

        # Persist
        await self._persist(offspring, result, org_id)

        return offspring, result

    async def mutate(
        self,
        config: MutationConfig,
        org_id: str | None = None,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Create a mutant variant of a single agent.

        Args:
            config: Mutation configuration.
            org_id: Organization ID for the offspring.

        Returns:
            Tuple of (mutant genome, breeding result).
        """
        parent = await self._registry.get(config.parent_id)

        if not parent.breeding.breedable:
            raise BreedingError(f"Agent '{parent.identity.name}' has breedable=False")

        offspring, result = await self._mutation.breed(parent, config)
        result.org_id = org_id

        await self._persist(offspring, result, org_id)

        return offspring, result

    async def fuse(
        self,
        config: FusionConfig,
        org_id: str | None = None,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Fuse 3+ agents into one super-agent.

        Args:
            config: Fusion configuration with parent IDs and weights.
            org_id: Organization ID for the offspring.

        Returns:
            Tuple of (fused genome, breeding result).
        """
        parents: list[AgentGenome] = []
        for pid in config.parent_ids:
            parent = await self._registry.get(pid)
            if not parent.breeding.breedable:
                raise BreedingError(f"Agent '{parent.identity.name}' has breedable=False")
            parents.append(parent)

        offspring, result = await self._fusion.breed(parents, config)
        result.org_id = org_id

        await self._persist(offspring, result, org_id)

        return offspring, result

    async def directed(
        self,
        config: DirectedConfig,
        org_id: str | None = None,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Breed with explicit human-directed trait mapping.

        Args:
            config: Directed configuration with trait_map.
            org_id: Organization ID for the offspring.

        Returns:
            Tuple of (offspring genome, breeding result).
        """
        parent_a = await self._registry.get(config.parent_a_id)
        parent_b = await self._registry.get(config.parent_b_id)

        offspring, result = await self._directed.breed(parent_a, parent_b, config)
        result.org_id = org_id

        await self._persist(offspring, result, org_id)

        return offspring, result

    async def _persist(
        self,
        offspring: AgentGenome,
        result: BreedingResult,
        org_id: str | None,
    ) -> None:
        """Persist offspring genome and breeding record to database."""
        # Save offspring as a new agent
        await self._registry.create_from_genome(offspring, org_id=org_id)

        # Save breeding history record
        await self._breeding_repo.insert(result.model_dump(mode="json"))
