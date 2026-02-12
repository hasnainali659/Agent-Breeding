"""Composite Judge — combines LLM judge and rule-based judge scores."""

from __future__ import annotations

from agentbreeding.evaluation.judges.llm_judge import LLMJudge
from agentbreeding.evaluation.judges.rule_judge import RuleJudge
from agentbreeding.models.evaluation import JudgeCriterion, JudgeFeedback


class CompositeJudge:
    """Combines LLM and rule-based evaluation.

    Uses rule-based checks for hard requirements (required/forbidden elements)
    and LLM judge for qualitative criteria. Final score is a weighted blend.
    """

    def __init__(self, llm_judge: LLMJudge | None = None):
        self._llm_judge = llm_judge or LLMJudge()
        self._rule_judge = RuleJudge()

    async def evaluate(
        self,
        agent_domain: str,
        task_description: str,
        input_message: str,
        agent_response: str,
        criteria: list[JudgeCriterion],
        required_elements: list[str],
        forbidden_elements: list[str],
        rule_weight: float = 0.3,
    ) -> tuple[JudgeFeedback, float, list[str], list[str], list[str]]:
        """Run composite evaluation.

        Args:
            agent_domain: Agent's domain.
            task_description: Task description.
            input_message: Original input.
            agent_response: Agent's response.
            criteria: LLM judge criteria.
            required_elements: Required elements for rule check.
            forbidden_elements: Forbidden elements for rule check.
            rule_weight: Weight for rule score vs LLM score (0.0-1.0).

        Returns:
            Tuple of (judge_feedback, combined_score, found_req, missing_req, found_forbidden).
        """
        # Run rule-based evaluation
        rule_score, found_req, missing_req, found_forbidden = self._rule_judge.evaluate(
            agent_response, required_elements, forbidden_elements,
        )

        # Run LLM evaluation
        llm_feedback = await self._llm_judge.evaluate(
            agent_domain=agent_domain,
            task_description=task_description,
            input_message=input_message,
            agent_response=agent_response,
            criteria=criteria,
        )

        # Blend scores
        llm_score = llm_feedback.overall
        combined = (rule_weight * rule_score) + ((1.0 - rule_weight) * llm_score)
        llm_feedback.overall = round(combined, 1)

        return llm_feedback, combined, found_req, missing_req, found_forbidden
