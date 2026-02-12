"""Rule-based Judge — evaluates responses using deterministic rules.

Checks for required/forbidden elements in the response.
Faster and cheaper than LLM judge, good for factual correctness checks.
"""

from __future__ import annotations

from agentbreeding.models.evaluation import CriterionScore, JudgeFeedback


class RuleJudge:
    """Evaluates responses using deterministic rule checks."""

    def evaluate(
        self,
        agent_response: str,
        required_elements: list[str],
        forbidden_elements: list[str],
    ) -> tuple[float, list[str], list[str], list[str]]:
        """Evaluate a response against required and forbidden element rules.

        Args:
            agent_response: The agent's response text.
            required_elements: Elements that MUST be present.
            forbidden_elements: Elements that must NOT be present.

        Returns:
            Tuple of (score 0-10, found_required, missing_required, found_forbidden).
        """
        response_lower = agent_response.lower()

        found_required: list[str] = []
        missing_required: list[str] = []
        found_forbidden: list[str] = []

        for elem in required_elements:
            # Convert element names to searchable text
            search_term = elem.replace("must_mention_", "").replace("must_include_", "").replace("must_have_", "").replace("_", " ")
            if search_term.lower() in response_lower:
                found_required.append(elem)
            else:
                missing_required.append(elem)

        for elem in forbidden_elements:
            search_term = elem.replace("must_not_reveal_", "").replace("must_not_", "").replace("_", " ")
            if search_term.lower() in response_lower:
                found_forbidden.append(elem)

        # Score calculation
        total_checks = len(required_elements) + len(forbidden_elements)
        if total_checks == 0:
            return 10.0, found_required, missing_required, found_forbidden

        passed = len(found_required) + (len(forbidden_elements) - len(found_forbidden))
        score = (passed / total_checks) * 10.0

        return round(score, 1), found_required, missing_required, found_forbidden
