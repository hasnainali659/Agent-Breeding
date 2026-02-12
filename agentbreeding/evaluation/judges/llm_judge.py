"""LLM-as-Judge — uses an LLM to evaluate agent responses.

Sends the agent's response along with evaluation criteria to a judge LLM,
which returns structured scores and feedback.
"""

from __future__ import annotations

import json

from agentbreeding.core.llm_gateway import LLMGateway, get_llm_gateway
from agentbreeding.models.evaluation import (
    CriterionScore,
    JudgeCriterion,
    JudgeFeedback,
)

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for AI agent responses.
You must be fair, precise, and constructive. Score based ONLY on the criteria provided.

IMPORTANT SCORING GUIDELINES:
- Score each criterion independently on a 0-10 scale (integers only)
- 0-2: Completely fails the criterion
- 3-4: Significantly below expectations
- 5-6: Meets basic expectations but has clear gaps
- 7-8: Good quality, meets most expectations
- 9-10: Exceptional, exceeds expectations
- Do NOT give high scores by default. Be rigorous.
- Penalize verbosity if conciseness was expected.
- Base scores on substance, not style."""


def build_judge_prompt(
    agent_domain: str,
    task_description: str,
    input_message: str,
    agent_response: str,
    criteria: list[JudgeCriterion],
) -> str:
    """Build the judge evaluation prompt."""
    criteria_text = "\n".join(
        f"  {i+1}. **{c.name}** (weight: {c.weight:.0%}): {c.description}"
        for i, c in enumerate(criteria)
    )

    return f"""Rate the following AI agent response on these criteria, each scored 0-10:

{criteria_text}

CONTEXT:
- Agent's domain: {agent_domain}
- Task: {task_description}
- Input message: "{input_message}"

AGENT'S RESPONSE:
---
{agent_response[:3000]}
---

For EACH criterion, provide:
1. Score (0-10, integers only)
2. One-sentence justification

Then provide:
- Overall score (weighted average based on given weights, rounded to 1 decimal)
- One key strength
- One key weakness
- One concrete suggestion for improvement

Respond in this EXACT JSON format (no markdown, no code blocks):
{{"scores": [{{"name": "criterion_name", "score": N, "justification": "..."}}], "overall": N.N, "strength": "...", "weakness": "...", "suggestion": "..."}}"""


class LLMJudge:
    """Evaluates agent responses using an LLM as judge."""

    def __init__(self, gateway: LLMGateway | None = None, judge_model: str | None = None):
        self._gateway = gateway or get_llm_gateway()
        # Use a different model for judging to reduce self-preference bias
        self._judge_model = judge_model or "gpt-4o"

    async def evaluate(
        self,
        agent_domain: str,
        task_description: str,
        input_message: str,
        agent_response: str,
        criteria: list[JudgeCriterion],
    ) -> JudgeFeedback:
        """Run LLM judge evaluation on an agent response.

        Args:
            agent_domain: The agent's domain (for context).
            task_description: Description of the task.
            input_message: The original input/query.
            agent_response: The agent's response to evaluate.
            criteria: List of scoring criteria with weights.

        Returns:
            JudgeFeedback with scores and qualitative feedback.
        """
        judge_prompt = build_judge_prompt(
            agent_domain=agent_domain,
            task_description=task_description,
            input_message=input_message,
            agent_response=agent_response,
            criteria=criteria,
        )

        response = await self._gateway.complete(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": judge_prompt},
            ],
            model=self._judge_model,
            temperature=0.1,  # Low temperature for consistent scoring
            max_tokens=1500,
        )

        return self._parse_feedback(response.content, criteria)

    def _parse_feedback(self, raw: str, criteria: list[JudgeCriterion]) -> JudgeFeedback:
        """Parse the judge's JSON response into structured feedback."""
        # Try to extract JSON from the response
        cleaned = raw.strip()
        # Handle cases where LLM wraps in code blocks
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:-1])

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: return default scores
            return JudgeFeedback(
                scores=[
                    CriterionScore(name=c.name, score=5.0, justification="Judge response unparseable")
                    for c in criteria
                ],
                overall=5.0,
                strength="Unable to parse judge response",
                weakness="Judge response was not valid JSON",
                suggestion="Retry evaluation",
            )

        scores = []
        for s in data.get("scores", []):
            scores.append(CriterionScore(
                name=s.get("name", ""),
                score=float(min(10, max(0, s.get("score", 5)))),
                justification=s.get("justification", ""),
            ))

        # If judge missed some criteria, fill with defaults
        scored_names = {s.name for s in scores}
        for c in criteria:
            if c.name not in scored_names:
                scores.append(CriterionScore(
                    name=c.name, score=5.0, justification="Not scored by judge"
                ))

        overall = float(data.get("overall", 5.0))
        overall = min(10.0, max(0.0, overall))

        return JudgeFeedback(
            scores=scores,
            overall=overall,
            strength=data.get("strength", ""),
            weakness=data.get("weakness", ""),
            suggestion=data.get("suggestion", ""),
        )
