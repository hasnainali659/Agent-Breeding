"""Selection Strategies — choose parent pairs for breeding.

Implements tournament, rank-based, and fitness-proportionate selection
as used in genetic algorithms.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from agentbreeding.models.genome import AgentGenome


class SelectionStrategy(ABC):
    """Base class for parent selection strategies."""

    @abstractmethod
    def select_pair(
        self,
        population: list[AgentGenome],
        rng: random.Random,
    ) -> tuple[AgentGenome, AgentGenome]:
        """Select two parents from the population for breeding."""
        ...

    def select_pairs(
        self,
        population: list[AgentGenome],
        n_pairs: int,
        rng: random.Random | None = None,
    ) -> list[tuple[AgentGenome, AgentGenome]]:
        """Select multiple parent pairs."""
        rng = rng or random.Random()
        pairs: list[tuple[AgentGenome, AgentGenome]] = []
        for _ in range(n_pairs):
            pair = self.select_pair(population, rng)
            pairs.append(pair)
        return pairs


class TournamentSelection(SelectionStrategy):
    """Tournament selection — pick K random agents, best one wins.

    Run two tournaments to get two parents. Ensures parents are different.
    """

    def __init__(self, tournament_size: int = 3):
        self.tournament_size = tournament_size

    def select_pair(
        self, population: list[AgentGenome], rng: random.Random
    ) -> tuple[AgentGenome, AgentGenome]:
        parent_a = self._tournament(population, rng)
        # Ensure parent_b is different
        attempts = 0
        while True:
            parent_b = self._tournament(population, rng)
            if parent_b.identity.agent_id != parent_a.identity.agent_id or attempts > 10:
                break
            attempts += 1
        return parent_a, parent_b

    def _tournament(self, population: list[AgentGenome], rng: random.Random) -> AgentGenome:
        k = min(self.tournament_size, len(population))
        contestants = rng.sample(population, k)
        return max(contestants, key=lambda a: a.fitness_score or 0.0)


class RankSelection(SelectionStrategy):
    """Rank-based selection — higher-ranked agents more likely to be chosen.

    Probability proportional to rank (not raw fitness), reducing pressure
    from extreme fitness values.
    """

    def select_pair(
        self, population: list[AgentGenome], rng: random.Random
    ) -> tuple[AgentGenome, AgentGenome]:
        parent_a = self._rank_select(population, rng)
        attempts = 0
        while True:
            parent_b = self._rank_select(population, rng)
            if parent_b.identity.agent_id != parent_a.identity.agent_id or attempts > 10:
                break
            attempts += 1
        return parent_a, parent_b

    def _rank_select(self, population: list[AgentGenome], rng: random.Random) -> AgentGenome:
        # Sort by fitness (ascending) so higher index = better rank
        sorted_pop = sorted(population, key=lambda a: a.fitness_score or 0.0)
        n = len(sorted_pop)
        # Rank weights: rank 1 gets weight 1, rank n gets weight n
        weights = list(range(1, n + 1))
        total = sum(weights)
        probs = [w / total for w in weights]

        r = rng.random()
        cumulative = 0.0
        for i, p in enumerate(probs):
            cumulative += p
            if r <= cumulative:
                return sorted_pop[i]
        return sorted_pop[-1]


class FitnessProportionateSelection(SelectionStrategy):
    """Fitness-proportionate (roulette wheel) selection.

    Probability of selection is proportional to fitness score.
    Warning: Can converge too quickly if fitness differences are large.
    """

    def select_pair(
        self, population: list[AgentGenome], rng: random.Random
    ) -> tuple[AgentGenome, AgentGenome]:
        parent_a = self._roulette(population, rng)
        attempts = 0
        while True:
            parent_b = self._roulette(population, rng)
            if parent_b.identity.agent_id != parent_a.identity.agent_id or attempts > 10:
                break
            attempts += 1
        return parent_a, parent_b

    def _roulette(self, population: list[AgentGenome], rng: random.Random) -> AgentGenome:
        fitnesses = [max(a.fitness_score or 0.001, 0.001) for a in population]
        total = sum(fitnesses)
        r = rng.random() * total
        cumulative = 0.0
        for agent, fit in zip(population, fitnesses):
            cumulative += fit
            if r <= cumulative:
                return agent
        return population[-1]


def get_selection_strategy(method: str, tournament_size: int = 3) -> SelectionStrategy:
    """Factory for selection strategies."""
    strategies: dict[str, SelectionStrategy] = {
        "tournament": TournamentSelection(tournament_size),
        "rank": RankSelection(),
        "fitness_proportionate": FitnessProportionateSelection(),
    }
    if method not in strategies:
        raise ValueError(f"Unknown selection method: {method}. Options: {list(strategies.keys())}")
    return strategies[method]
