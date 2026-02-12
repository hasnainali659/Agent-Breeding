"""Tests for the evaluation arena — task loading, fitness calculation, judges."""

from pathlib import Path

import pytest

from agentbreeding.evaluation.fitness import FitnessCalculator
from agentbreeding.evaluation.judges.rule_judge import RuleJudge
from agentbreeding.evaluation.task_loader import (
    load_builtin_tasks,
    load_task_suite,
    load_tasks_from_yaml,
)
from agentbreeding.models.evaluation import (
    CriterionScore,
    FitnessBreakdown,
    JudgeFeedback,
    TaskResult,
)


# ─── Task Loader Tests ────────────────────────────────────────────────


class TestTaskLoader:
    def test_load_sales_tasks(self) -> None:
        tasks_file = Path(__file__).parent.parent / "agentbreeding" / "evaluation" / "tasks" / "sales.yaml"
        if tasks_file.exists():
            tasks = load_tasks_from_yaml(tasks_file)
            assert len(tasks) >= 5
            assert all(t.domain == "sales" for t in tasks)
            assert all(t.id.startswith("sales_") for t in tasks)

    def test_load_marketing_tasks(self) -> None:
        tasks_file = Path(__file__).parent.parent / "agentbreeding" / "evaluation" / "tasks" / "marketing.yaml"
        if tasks_file.exists():
            tasks = load_tasks_from_yaml(tasks_file)
            assert len(tasks) >= 5
            assert all(t.domain == "marketing" for t in tasks)

    def test_load_support_tasks(self) -> None:
        tasks_file = Path(__file__).parent.parent / "agentbreeding" / "evaluation" / "tasks" / "support.yaml"
        if tasks_file.exists():
            tasks = load_tasks_from_yaml(tasks_file)
            assert len(tasks) >= 4
            assert all(t.domain == "support" for t in tasks)

    def test_load_cross_domain_tasks(self) -> None:
        tasks_file = Path(__file__).parent.parent / "agentbreeding" / "evaluation" / "tasks" / "cross_domain.yaml"
        if tasks_file.exists():
            tasks = load_tasks_from_yaml(tasks_file)
            assert len(tasks) >= 3

    def test_load_builtin_all(self) -> None:
        tasks = load_builtin_tasks()
        assert len(tasks) >= 15  # At least 15 across all domains

    def test_load_builtin_filtered(self) -> None:
        sales_tasks = load_builtin_tasks(domain="sales")
        assert len(sales_tasks) >= 5
        # Should include cross-domain tasks too
        domains = {t.domain for t in sales_tasks}
        assert "sales" in domains

    def test_load_suite_quick(self) -> None:
        tasks = load_task_suite("quick")
        assert len(tasks) >= 1  # At least 1 task per available domain
        # All should be easy difficulty
        difficulties = {t.difficulty.value for t in tasks}
        assert "easy" in difficulties

    def test_load_suite_all(self) -> None:
        tasks = load_task_suite("all")
        assert len(tasks) >= 15

    def test_load_suite_domain_standard(self) -> None:
        tasks = load_task_suite("sales_standard")
        assert len(tasks) >= 5
        assert all(t.domain in ("sales", "cross_domain") for t in tasks)

    def test_task_has_criteria(self) -> None:
        tasks = load_builtin_tasks()
        for task in tasks:
            if task.evaluation.method.value in ("llm_judge", "composite"):
                assert len(task.evaluation.judge_criteria) > 0, f"Task {task.id} has no criteria"
                # Check weights sum to ~1.0
                total = sum(c.weight for c in task.evaluation.judge_criteria)
                assert abs(total - 1.0) < 0.02, f"Task {task.id} criteria weights sum to {total}"

    def test_task_difficulty_levels(self) -> None:
        tasks = load_builtin_tasks()
        difficulties = {t.difficulty.value for t in tasks}
        assert "easy" in difficulties
        assert "medium" in difficulties
        assert "hard" in difficulties


# ─── Rule Judge Tests ─────────────────────────────────────────────────


class TestRuleJudge:
    def test_all_required_present(self) -> None:
        judge = RuleJudge()
        score, found, missing, forbidden = judge.evaluate(
            "The price is $99. Click here to buy now!",
            required_elements=["must_mention_price", "must_include_buy"],
            forbidden_elements=[],
        )
        assert score == 10.0
        assert len(found) == 2
        assert len(missing) == 0

    def test_missing_required(self) -> None:
        judge = RuleJudge()
        score, found, missing, _ = judge.evaluate(
            "Thanks for your interest!",
            required_elements=["must_mention_price", "must_include_cta"],
            forbidden_elements=[],
        )
        assert score < 10.0
        assert len(missing) > 0

    def test_forbidden_found(self) -> None:
        judge = RuleJudge()
        score, _, _, found_forbidden = judge.evaluate(
            "Our internal cost is $50 but we sell for $99.",
            required_elements=[],
            forbidden_elements=["must_not_reveal_cost"],
        )
        assert score < 10.0
        assert len(found_forbidden) > 0

    def test_empty_rules(self) -> None:
        judge = RuleJudge()
        score, _, _, _ = judge.evaluate("Any response", [], [])
        assert score == 10.0


# ─── Fitness Calculator Tests ─────────────────────────────────────────


class TestFitnessCalculator:
    def _make_results(self, scores: list[float], tokens: list[int] | None = None) -> list[TaskResult]:
        results = []
        for i, score in enumerate(scores):
            results.append(TaskResult(
                task_id=f"task_{i}",
                agent_id="test-agent",
                score=score,
                response=f"Response {i}",
                tokens_used=tokens[i] if tokens else 1000,
                cost_usd=0.01,
            ))
        return results

    def test_basic_fitness(self) -> None:
        calc = FitnessCalculator()
        results = self._make_results([8.0, 7.0, 9.0])
        fitness = calc.calculate("test-agent", results)

        assert 0.0 <= fitness.overall <= 1.0
        assert fitness.tasks_completed == 3
        assert fitness.breakdown.quality > 0

    def test_perfect_scores(self) -> None:
        calc = FitnessCalculator()
        results = self._make_results([10.0, 10.0, 10.0], tokens=[500, 500, 500])
        fitness = calc.calculate("test-agent", results)

        assert fitness.overall > 0.8
        assert fitness.breakdown.quality == 1.0

    def test_zero_scores(self) -> None:
        calc = FitnessCalculator()
        results = self._make_results([0.0, 0.0, 0.0])
        fitness = calc.calculate("test-agent", results)

        assert fitness.overall < 0.3
        assert fitness.breakdown.quality == 0.0

    def test_empty_results(self) -> None:
        calc = FitnessCalculator()
        fitness = calc.calculate("test-agent", [])

        assert fitness.overall == 0.0
        assert fitness.tasks_completed == 0

    def test_consistency_high(self) -> None:
        calc = FitnessCalculator()
        # Very consistent scores
        results = self._make_results([7.0, 7.1, 6.9, 7.0, 7.0])
        fitness = calc.calculate("test-agent", results)
        assert fitness.breakdown.consistency > 0.8

    def test_consistency_low(self) -> None:
        calc = FitnessCalculator()
        # Very inconsistent scores
        results = self._make_results([1.0, 10.0, 2.0, 9.0, 3.0])
        fitness = calc.calculate("test-agent", results)
        assert fitness.breakdown.consistency < 0.7

    def test_efficiency_good(self) -> None:
        calc = FitnessCalculator()
        # Low token usage = high efficiency
        results = self._make_results([7.0, 7.0], tokens=[500, 600])
        fitness = calc.calculate("test-agent", results)
        assert fitness.breakdown.efficiency > 0.8

    def test_efficiency_poor(self) -> None:
        calc = FitnessCalculator()
        # High token usage = low efficiency
        results = self._make_results([7.0, 7.0], tokens=[10000, 12000])
        fitness = calc.calculate("test-agent", results)
        assert fitness.breakdown.efficiency < 0.3

    def test_cost_tracking(self) -> None:
        calc = FitnessCalculator()
        results = self._make_results([7.0, 8.0])
        fitness = calc.calculate("test-agent", results)

        assert fitness.total_cost_usd == 0.02  # 2 * 0.01
        assert fitness.total_tokens == 2000    # 2 * 1000

    def test_custom_weights(self) -> None:
        # Quality-only weights
        calc = FitnessCalculator(weights={
            "quality": 1.0, "accuracy": 0.0,
            "efficiency": 0.0, "tool_usage": 0.0, "consistency": 0.0,
        })
        results = self._make_results([10.0])
        fitness = calc.calculate("test-agent", results)
        assert fitness.overall == fitness.breakdown.quality

    def test_judge_feedback_affects_accuracy(self) -> None:
        calc = FitnessCalculator()
        results = [TaskResult(
            task_id="t1",
            agent_id="test-agent",
            score=8.0,
            response="Good response",
            tokens_used=1000,
            cost_usd=0.01,
            judge_feedback=JudgeFeedback(
                scores=[
                    CriterionScore(name="accuracy", score=9.0, justification="Very accurate"),
                    CriterionScore(name="relevance", score=7.0, justification="Relevant"),
                ],
                overall=8.0,
            ),
        )]
        fitness = calc.calculate("test-agent", results)
        assert fitness.breakdown.accuracy > 0  # Should pick up accuracy from judge
