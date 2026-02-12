"""Tests for the evolution system — selection, diversity, adaptive mutation, population."""

import random

import pytest

from agentbreeding.evolution.adaptive import AdaptiveMutation
from agentbreeding.evolution.diversity import (
    calculate_population_diversity,
    needs_diversity_injection,
    suggest_diversity_actions,
)
from agentbreeding.evolution.selection import (
    FitnessProportionateSelection,
    RankSelection,
    TournamentSelection,
    get_selection_strategy,
)
from agentbreeding.models.genome import (
    AgentDomain,
    AgentGenome,
    Capabilities,
    Identity,
    PersonalityTraits,
)


# ─── Fixtures ──────────────────────────────────────────────────────────

def make_population(n: int = 10) -> list[AgentGenome]:
    """Create a diverse test population with fitness scores."""
    agents: list[AgentGenome] = []
    rng = random.Random(42)
    domains = list(AgentDomain)

    for i in range(n):
        agent = AgentGenome(
            identity=Identity(
                agent_id=f"agent-{i:03d}",
                name=f"Agent {i}",
                domain=domains[i % len(domains)],
            ),
            personality=PersonalityTraits(
                warmth=rng.random(),
                creativity=rng.random(),
                assertiveness=rng.random(),
                empathy=rng.random(),
            ),
            capabilities=Capabilities(
                primary=[f"skill_{i}_{j}" for j in range(rng.randint(1, 5))],
            ),
            fitness_score=round(rng.uniform(0.2, 0.9), 3),
        )
        agents.append(agent)
    return agents


# ─── Selection Strategy Tests ──────────────────────────────────────────


class TestTournamentSelection:
    def test_selects_pair(self) -> None:
        pop = make_population(10)
        selector = TournamentSelection(tournament_size=3)
        rng = random.Random(42)

        a, b = selector.select_pair(pop, rng)
        assert a.identity.agent_id != b.identity.agent_id

    def test_select_multiple_pairs(self) -> None:
        pop = make_population(10)
        selector = TournamentSelection(tournament_size=3)

        pairs = selector.select_pairs(pop, 5)
        assert len(pairs) == 5
        for a, b in pairs:
            assert isinstance(a, AgentGenome)
            assert isinstance(b, AgentGenome)

    def test_bias_toward_fitter(self) -> None:
        """Tournament selection should favor fitter agents over many samples."""
        pop = make_population(20)
        selector = TournamentSelection(tournament_size=5)
        rng = random.Random(42)

        selected_ids: list[str] = []
        for _ in range(100):
            a, b = selector.select_pair(pop, rng)
            selected_ids.extend([a.identity.agent_id, b.identity.agent_id])

        # Find the fittest agent
        best = max(pop, key=lambda a: a.fitness_score or 0)
        best_count = selected_ids.count(best.identity.agent_id)
        # Best agent should be selected more than average (avg = 100*2/20 = 10)
        assert best_count > 5


class TestRankSelection:
    def test_selects_pair(self) -> None:
        pop = make_population(10)
        selector = RankSelection()
        rng = random.Random(42)

        a, b = selector.select_pair(pop, rng)
        assert a.identity.agent_id != b.identity.agent_id

    def test_all_agents_can_be_selected(self) -> None:
        pop = make_population(5)
        selector = RankSelection()
        rng = random.Random(42)

        selected_ids: set[str] = set()
        for _ in range(200):
            a, b = selector.select_pair(pop, rng)
            selected_ids.add(a.identity.agent_id)
            selected_ids.add(b.identity.agent_id)

        # All agents should be selected at least once
        assert len(selected_ids) == 5


class TestFitnessProportionateSelection:
    def test_selects_pair(self) -> None:
        pop = make_population(10)
        selector = FitnessProportionateSelection()
        rng = random.Random(42)

        a, b = selector.select_pair(pop, rng)
        assert a.identity.agent_id != b.identity.agent_id


class TestSelectionFactory:
    def test_get_tournament(self) -> None:
        s = get_selection_strategy("tournament", 3)
        assert isinstance(s, TournamentSelection)

    def test_get_rank(self) -> None:
        s = get_selection_strategy("rank")
        assert isinstance(s, RankSelection)

    def test_get_fitness_proportionate(self) -> None:
        s = get_selection_strategy("fitness_proportionate")
        assert isinstance(s, FitnessProportionateSelection)

    def test_invalid_strategy(self) -> None:
        with pytest.raises(ValueError, match="Unknown selection method"):
            get_selection_strategy("invalid")


# ─── Diversity Tests ──────────────────────────────────────────────────


class TestDiversity:
    def test_diverse_population(self) -> None:
        pop = make_population(10)
        diversity = calculate_population_diversity(pop)
        assert 0.0 <= diversity <= 1.0
        assert diversity > 0.1  # Random pop should have some diversity

    def test_identical_population(self) -> None:
        # Create population of near-identical agents
        base = AgentGenome(
            identity=Identity(agent_id="base", name="Base", domain=AgentDomain.SALES),
            personality=PersonalityTraits(warmth=0.5),
        )
        pop = []
        for i in range(5):
            clone = base.model_copy(deep=True)
            clone.identity.agent_id = f"clone-{i}"
            pop.append(clone)

        diversity = calculate_population_diversity(pop)
        assert diversity < 0.3  # Should be low

    def test_needs_injection(self) -> None:
        assert needs_diversity_injection(0.1, 0.30) is True
        assert needs_diversity_injection(0.5, 0.30) is False

    def test_suggest_actions_low(self) -> None:
        actions = suggest_diversity_actions(0.25, 0.30)
        assert len(actions) > 0

    def test_suggest_actions_critical(self) -> None:
        actions = suggest_diversity_actions(0.05, 0.30)
        assert "inject_random_mutations_high" in actions

    def test_suggest_actions_ok(self) -> None:
        actions = suggest_diversity_actions(0.5, 0.30)
        assert len(actions) == 0


# ─── Adaptive Mutation Tests ──────────────────────────────────────────


class TestAdaptiveMutation:
    def test_base_rate_no_history(self) -> None:
        am = AdaptiveMutation(base_rate=0.15)
        rate = am.calculate_rate([])
        assert rate == 0.15

    def test_base_rate_single_entry(self) -> None:
        am = AdaptiveMutation(base_rate=0.15)
        rate = am.calculate_rate([0.5])
        assert rate == 0.15

    def test_improving_reduces_rate(self) -> None:
        am = AdaptiveMutation(base_rate=0.15)
        # Consistently improving fitness
        history = [0.3, 0.4, 0.5, 0.6, 0.7]
        rate = am.calculate_rate(history)
        assert rate < 0.15  # Should be reduced

    def test_plateauing_increases_rate(self) -> None:
        am = AdaptiveMutation(base_rate=0.15)
        # Flat fitness
        history = [0.5, 0.501, 0.499, 0.500, 0.501]
        rate = am.calculate_rate(history)
        assert rate > 0.15  # Should be increased

    def test_declining_moderate_increase(self) -> None:
        am = AdaptiveMutation(base_rate=0.15)
        # Declining fitness
        history = [0.7, 0.6, 0.5, 0.4, 0.3]
        rate = am.calculate_rate(history)
        assert rate >= 0.15  # Should be at least base rate

    def test_rate_bounded(self) -> None:
        am = AdaptiveMutation(base_rate=0.15, min_rate=0.05, max_rate=0.40)
        # Even with extreme plateau, rate should not exceed max
        history = [0.5] * 20
        rate = am.calculate_rate(history)
        assert rate <= 0.40
        assert rate >= 0.05
