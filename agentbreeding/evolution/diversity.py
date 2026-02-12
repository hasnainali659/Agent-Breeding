"""Diversity Maintenance — prevents gene pool convergence.

Monitors genome similarity across the population and injects mutations
when diversity drops below threshold.
"""

from __future__ import annotations

from agentbreeding.models.genome import AgentGenome
from agentbreeding.utils.validators import calculate_genome_similarity


def calculate_population_diversity(population: list[AgentGenome]) -> float:
    """Calculate average pairwise diversity in the population.

    Diversity = 1 - average_similarity.
    Range: 0.0 (all identical) to 1.0 (all completely different).

    For efficiency, samples pairs rather than computing all O(n^2) pairs.
    """
    if len(population) < 2:
        return 1.0  # Single agent = max diversity trivially

    similarities: list[float] = []
    n = len(population)

    # Sample up to 50 random pairs for efficiency
    import random
    rng = random.Random(42)
    max_pairs = min(50, n * (n - 1) // 2)

    sampled: set[tuple[int, int]] = set()
    while len(sampled) < max_pairs:
        i = rng.randint(0, n - 1)
        j = rng.randint(0, n - 1)
        if i != j and (i, j) not in sampled and (j, i) not in sampled:
            sampled.add((i, j))
            sim = calculate_genome_similarity(population[i], population[j])
            similarities.append(sim)

    if not similarities:
        return 1.0

    avg_similarity = sum(similarities) / len(similarities)
    return round(1.0 - avg_similarity, 3)


def needs_diversity_injection(
    diversity_score: float,
    min_diversity: float = 0.30,
) -> bool:
    """Check if the population needs diversity injection."""
    return diversity_score < min_diversity


def suggest_diversity_actions(
    diversity_score: float,
    min_diversity: float = 0.30,
) -> list[str]:
    """Suggest actions to increase population diversity."""
    if diversity_score >= min_diversity:
        return []

    actions: list[str] = []
    deficit = min_diversity - diversity_score

    if deficit > 0.2:
        actions.append("inject_random_mutations_high")
        actions.append("import_marketplace_agents")
    elif deficit > 0.1:
        actions.append("inject_random_mutations_medium")
        actions.append("increase_mutation_rate")
    else:
        actions.append("inject_random_mutations_low")

    return actions
