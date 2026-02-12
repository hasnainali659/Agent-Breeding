"""Epoch Manager — runs one complete evolution cycle.

An epoch is:
1. SELECT parent pairs from current population
2. BREED offspring via crossover
3. EVALUATE all offspring through the arena
4. NATURAL SELECTION — promote top, archive middle, retire bottom
5. DIVERSITY CHECK — inject mutations if population converged
6. ELITISM — best agent always preserved

This is the core evolution loop that drives agent improvement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from agentbreeding.breeding.engine import BreedingEngine
from agentbreeding.core.database import Database
from agentbreeding.core.registry import AgentRegistry
from agentbreeding.evaluation.arena import EvalArena
from agentbreeding.evolution.adaptive import AdaptiveMutation
from agentbreeding.evolution.diversity import (
    calculate_population_diversity,
    needs_diversity_injection,
)
from agentbreeding.evolution.population import PopulationManager, PopulationStats
from agentbreeding.evolution.selection import get_selection_strategy
from agentbreeding.models.breeding import CrossoverConfig, MutationConfig
from agentbreeding.models.genome import AgentGenome
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.evolution")


@dataclass
class EpochConfig:
    """Configuration for an evolution epoch."""

    population_size: int = 20
    offspring_per_epoch: int = 5
    selection_method: str = "tournament"
    tournament_size: int = 3
    task_suite: str = "quick"

    # Selection thresholds
    promote_pct: float = 0.20
    archive_pct: float = 0.60
    retire_pct: float = 0.20

    # Mutation
    base_mutation_rate: float = 0.15
    adaptive_mutation: bool = True

    # Diversity
    min_diversity_score: float = 0.30
    diversity_mutations: int = 2  # Extra mutants to inject when diversity is low

    # Elitism
    preserve_top_n: int = 1
    hall_of_fame_size: int = 10


@dataclass
class EpochResult:
    """Result of a single evolution epoch."""

    epoch_number: int
    population_before: PopulationStats = field(default_factory=PopulationStats)
    population_after: PopulationStats = field(default_factory=PopulationStats)
    offspring_bred: int = 0
    offspring_ids: list[str] = field(default_factory=list)
    promoted: list[str] = field(default_factory=list)
    archived: list[str] = field(default_factory=list)
    retired: list[str] = field(default_factory=list)
    best_agent_id: str = ""
    best_fitness: float = 0.0
    avg_fitness: float = 0.0
    diversity_score: float = 0.0
    mutation_rate_used: float = 0.0
    diversity_injected: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    org_id: str | None = None


class EpochManager:
    """Runs a single evolution epoch."""

    def __init__(
        self,
        registry: AgentRegistry | None = None,
        breeding_engine: BreedingEngine | None = None,
        arena: EvalArena | None = None,
        population: PopulationManager | None = None,
    ):
        self._registry = registry or AgentRegistry()
        self._breeding = breeding_engine or BreedingEngine(self._registry)
        self._arena = arena or EvalArena(self._registry)
        self._population = population or PopulationManager(self._registry)
        self._adaptive = AdaptiveMutation()
        self._fitness_history: list[float] = []

    async def run_epoch(
        self,
        epoch_number: int,
        config: EpochConfig | None = None,
        org_id: str | None = None,
        domain: str | None = None,
    ) -> EpochResult:
        """Run a single evolution epoch.

        Args:
            epoch_number: The epoch number (1-indexed).
            config: Epoch configuration.
            org_id: Organization scope.
            domain: Domain scope (e.g., "sales").

        Returns:
            EpochResult with full details.
        """
        cfg = config or EpochConfig()
        result = EpochResult(epoch_number=epoch_number, org_id=org_id)

        logger.info(f"═══ EPOCH {epoch_number} ═══")

        # 0. Snapshot population before
        result.population_before = await self._population.get_stats(org_id, domain)
        logger.info(
            f"Population: {result.population_before.active} active, "
            f"{result.population_before.archived} archived, "
            f"{result.population_before.retired} retired"
        )

        # 1. GET CURRENT POPULATION
        population = await self._population.get_scored_agents(org_id, domain)
        if len(population) < 2:
            logger.warning("Need at least 2 scored agents for evolution. Run evaluation first.")
            result.completed_at = datetime.now(timezone.utc)
            return result

        # 2. CALCULATE MUTATION RATE
        if cfg.adaptive_mutation and self._fitness_history:
            mutation_rate = self._adaptive.calculate_rate(self._fitness_history)
            logger.info(f"Adaptive mutation rate: {mutation_rate:.3f}")
        else:
            mutation_rate = cfg.base_mutation_rate
        result.mutation_rate_used = mutation_rate

        # 3. SELECT PARENT PAIRS
        selector = get_selection_strategy(cfg.selection_method, cfg.tournament_size)
        import random
        rng = random.Random()
        pairs = selector.select_pairs(population, cfg.offspring_per_epoch, rng)
        logger.info(f"Selected {len(pairs)} parent pairs via {cfg.selection_method}")

        # 4. BREED OFFSPRING
        offspring_ids: list[str] = []
        for i, (parent_a, parent_b) in enumerate(pairs):
            try:
                breed_config = CrossoverConfig(
                    parent_a_id=parent_a.identity.agent_id,
                    parent_b_id=parent_b.identity.agent_id,
                    dominance_weight=0.6,
                    mutation_rate=mutation_rate,
                )
                offspring, breed_result = await self._breeding.crossover(breed_config, org_id)
                offspring_ids.append(offspring.identity.agent_id)
                logger.info(
                    f"  Bred: {offspring.identity.name} "
                    f"({parent_a.identity.name} x {parent_b.identity.name})"
                )
            except Exception as e:
                logger.warning(f"  Breeding pair {i} failed: {e}")

        result.offspring_bred = len(offspring_ids)
        result.offspring_ids = offspring_ids

        # 5. EVALUATE ALL AGENTS (existing + new)
        all_active = await self._population.get_active(org_id, domain)
        all_ids = [a.identity.agent_id for a in all_active]
        logger.info(f"Evaluating {len(all_ids)} agents on '{cfg.task_suite}' suite...")

        eval_run = await self._arena.evaluate(
            all_ids, task_suite=cfg.task_suite, epoch=epoch_number, org_id=org_id
        )

        # 6. NATURAL SELECTION
        # Re-fetch with updated fitness scores
        scored_population = await self._population.get_scored_agents(org_id, domain)
        if scored_population:
            selection_result = await self._population.apply_selection(
                scored_population,
                promote_pct=cfg.promote_pct,
                archive_pct=cfg.archive_pct,
                retire_pct=cfg.retire_pct,
                preserve_top_n=cfg.preserve_top_n,
            )
            result.promoted = selection_result["promoted"]
            result.archived = selection_result["archived"]
            result.retired = selection_result["retired"]
            logger.info(
                f"Selection: {len(result.promoted)} promoted, "
                f"{len(result.archived)} archived, {len(result.retired)} retired"
            )

        # 7. DIVERSITY CHECK
        current_pop = await self._population.get_active(org_id, domain)
        if len(current_pop) >= 2:
            diversity = calculate_population_diversity(current_pop)
            result.diversity_score = diversity
            logger.info(f"Diversity score: {diversity:.3f}")

            if needs_diversity_injection(diversity, cfg.min_diversity_score):
                logger.info("Low diversity detected — injecting mutations...")
                injected = 0
                for agent in current_pop[:cfg.diversity_mutations]:
                    try:
                        mut_config = MutationConfig(
                            parent_id=agent.identity.agent_id,
                            mutation_rate=min(0.4, mutation_rate * 2),
                        )
                        await self._breeding.mutate(mut_config, org_id)
                        injected += 1
                    except Exception:
                        pass
                result.diversity_injected = injected
                logger.info(f"Injected {injected} diversity mutants")

        # 8. RECORD RESULTS
        result.population_after = await self._population.get_stats(org_id, domain)
        result.best_fitness = result.population_after.best_fitness
        result.best_agent_id = result.population_after.best_agent_id
        result.avg_fitness = result.population_after.avg_fitness
        result.completed_at = datetime.now(timezone.utc)

        # Update fitness history for adaptive mutation
        self._fitness_history.append(result.avg_fitness)

        logger.info(
            f"Epoch {epoch_number} complete: "
            f"best={result.best_fitness:.3f}, avg={result.avg_fitness:.3f}"
        )

        return result

    async def run_epochs(
        self,
        n_epochs: int,
        config: EpochConfig | None = None,
        org_id: str | None = None,
        domain: str | None = None,
    ) -> list[EpochResult]:
        """Run multiple evolution epochs sequentially."""
        results: list[EpochResult] = []
        for i in range(1, n_epochs + 1):
            result = await self.run_epoch(i, config, org_id, domain)
            results.append(result)
        return results
