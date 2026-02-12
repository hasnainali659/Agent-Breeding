"""Fitness Calculator — computes composite fitness scores from task results.

Aggregates individual task scores into a single 0.0-1.0 fitness score
used for ranking, selection, and evolution decisions.
"""

from __future__ import annotations

from agentbreeding.models.evaluation import FitnessBreakdown, FitnessScore, TaskResult


# Default fitness weights
DEFAULT_WEIGHTS = {
    "quality": 0.35,
    "accuracy": 0.25,
    "efficiency": 0.15,
    "tool_usage": 0.15,
    "consistency": 0.10,
}


class FitnessCalculator:
    """Computes composite fitness scores from evaluation task results.

    Fitness range: 0.0 to 1.0 (higher = better).
    """

    def __init__(self, weights: dict[str, float] | None = None):
        self._weights = weights or DEFAULT_WEIGHTS

    def calculate(
        self,
        agent_id: str,
        task_results: list[TaskResult],
        epoch: int | None = None,
    ) -> FitnessScore:
        """Calculate composite fitness from task results.

        Args:
            agent_id: The agent being scored.
            task_results: List of individual task evaluation results.
            epoch: Optional evolution epoch number.

        Returns:
            FitnessScore with overall score and breakdown.
        """
        if not task_results:
            return FitnessScore(
                agent_id=agent_id,
                overall=0.0,
                breakdown=FitnessBreakdown(),
                tasks_completed=0,
                epoch=epoch,
            )

        # Calculate sub-scores
        quality = self._quality_score(task_results)
        accuracy = self._accuracy_score(task_results)
        efficiency = self._efficiency_score(task_results)
        tool_usage = self._tool_usage_score(task_results)
        consistency = self._consistency_score(task_results)

        breakdown = FitnessBreakdown(
            quality=round(quality, 3),
            accuracy=round(accuracy, 3),
            efficiency=round(efficiency, 3),
            tool_usage=round(tool_usage, 3),
            consistency=round(consistency, 3),
        )

        # Weighted sum
        overall = (
            self._weights["quality"] * quality
            + self._weights["accuracy"] * accuracy
            + self._weights["efficiency"] * efficiency
            + self._weights["tool_usage"] * tool_usage
            + self._weights["consistency"] * consistency
        )
        overall = max(0.0, min(1.0, round(overall, 3)))

        return FitnessScore(
            agent_id=agent_id,
            overall=overall,
            breakdown=breakdown,
            tasks_completed=len(task_results),
            total_cost_usd=round(sum(r.cost_usd for r in task_results), 6),
            total_tokens=sum(r.tokens_used for r in task_results),
            epoch=epoch,
        )

    def _quality_score(self, results: list[TaskResult]) -> float:
        """Average LLM judge score, normalized to 0-1."""
        scores = [r.score for r in results if r.score > 0]
        if not scores:
            return 0.0
        return sum(scores) / len(scores) / 10.0  # Judge scores are 0-10

    def _accuracy_score(self, results: list[TaskResult]) -> float:
        """Factual correctness based on rule checks and judge accuracy scores."""
        scores: list[float] = []
        for r in results:
            if r.judge_feedback and r.judge_feedback.scores:
                for cs in r.judge_feedback.scores:
                    if cs.name.lower() in ("accuracy", "data_accuracy", "information_preserved"):
                        scores.append(cs.score / 10.0)
            # Rule-based: penalize for missing required elements
            if r.required_elements_missing:
                total = len(r.required_elements_found) + len(r.required_elements_missing)
                if total > 0:
                    scores.append(len(r.required_elements_found) / total)
            # Penalize for forbidden elements found
            if r.forbidden_elements_found:
                scores.append(0.0)

        if not scores:
            # Fallback: use overall task scores as proxy
            return self._quality_score(results)
        return sum(scores) / len(scores)

    def _efficiency_score(self, results: list[TaskResult]) -> float:
        """Token efficiency — lower token usage for same quality = higher efficiency.

        Uses a reference of ~2000 tokens per task as "efficient".
        """
        if not results:
            return 0.0

        scores: list[float] = []
        for r in results:
            if r.tokens_used > 0:
                # Efficiency curve: 500 tokens = 1.0, 2000 = 0.7, 5000 = 0.3, 10000+ = 0.1
                efficiency = min(1.0, 2000.0 / max(r.tokens_used, 1))
                # Don't penalize too much for reasonable token counts
                efficiency = max(0.1, efficiency)
                scores.append(efficiency)

        return sum(scores) / len(scores) if scores else 0.5

    def _tool_usage_score(self, results: list[TaskResult]) -> float:
        """Score for correct tool selection and usage.

        Currently a placeholder — returns quality score as proxy.
        Full implementation requires tool call tracking in the runtime.
        """
        # TODO: Implement proper tool usage scoring when tool calls are tracked
        tool_scores: list[float] = []
        for r in results:
            if r.judge_feedback and r.judge_feedback.scores:
                for cs in r.judge_feedback.scores:
                    if cs.name.lower() in ("tool_usage", "actionability", "cta"):
                        tool_scores.append(cs.score / 10.0)

        if tool_scores:
            return sum(tool_scores) / len(tool_scores)
        return self._quality_score(results)

    def _consistency_score(self, results: list[TaskResult]) -> float:
        """How consistent are the agent's scores across tasks.

        Low variance = high consistency.
        """
        scores = [r.score for r in results if r.score > 0]
        if len(scores) < 2:
            return 0.5  # Not enough data

        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        std_dev = variance ** 0.5

        # Convert std_dev to consistency: low std = high consistency
        # std_dev of 0 = 1.0, std_dev of 3+ = ~0.1
        consistency = max(0.1, 1.0 - (std_dev / 5.0))
        return min(1.0, consistency)
