"""Eval Runner — executes evaluation tasks against agents and collects results."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from agentbreeding.core.llm_gateway import LLMGateway, get_llm_gateway
from agentbreeding.core.runtime import AgentRuntime
from agentbreeding.evaluation.judges.composite import CompositeJudge
from agentbreeding.evaluation.judges.llm_judge import LLMJudge
from agentbreeding.evaluation.judges.rule_judge import RuleJudge
from agentbreeding.models.evaluation import (
    EvalScoringMethod,
    EvalTask,
    TaskResult,
)
from agentbreeding.models.genome import AgentGenome
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.eval_runner")


class EvalRunner:
    """Executes evaluation tasks against agents and scores responses.

    For each (agent, task) pair:
    1. Execute the agent on the task input
    2. Score the response using the task's evaluation method
    3. Return a TaskResult with score, feedback, and metadata
    """

    def __init__(
        self,
        runtime: AgentRuntime | None = None,
        gateway: LLMGateway | None = None,
    ):
        self._runtime = runtime or AgentRuntime(gateway)
        self._gateway = gateway or get_llm_gateway()
        self._llm_judge = LLMJudge(self._gateway)
        self._rule_judge = RuleJudge()
        self._composite_judge = CompositeJudge(self._llm_judge)

    async def run_task(
        self,
        agent: AgentGenome,
        task: EvalTask,
    ) -> TaskResult:
        """Run a single evaluation task against an agent.

        Args:
            agent: The agent genome to evaluate.
            task: The evaluation task to run.

        Returns:
            TaskResult with score and metadata.
        """
        agent_id = agent.identity.agent_id
        start = time.monotonic()

        # 1. Execute the agent on the task
        try:
            response = await self._runtime.execute(
                genome=agent,
                task=task.input.message,
                context=task.input.context if task.input.context else None,
            )
            agent_response = response.content
            tokens_used = response.tokens_total
            cost_usd = response.cost_usd
        except Exception as e:
            logger.warning(f"Agent {agent_id} failed on task {task.id}: {e}")
            return TaskResult(
                task_id=task.id,
                agent_id=agent_id,
                score=0.0,
                response=f"[ERROR] Agent execution failed: {e}",
                tokens_used=0,
                cost_usd=0.0,
                latency_ms=int((time.monotonic() - start) * 1000),
            )

        latency_ms = int((time.monotonic() - start) * 1000)

        # 2. Score the response based on evaluation method
        judge_feedback = None
        found_req: list[str] = []
        missing_req: list[str] = []
        found_forbidden: list[str] = []

        eval_cfg = task.evaluation

        if eval_cfg.method == EvalScoringMethod.LLM_JUDGE:
            if eval_cfg.judge_criteria:
                judge_feedback = await self._llm_judge.evaluate(
                    agent_domain=agent.identity.domain.value,
                    task_description=task.description,
                    input_message=task.input.message,
                    agent_response=agent_response,
                    criteria=eval_cfg.judge_criteria,
                )
                score = judge_feedback.overall
                # Add judge LLM cost
                # (Cost is tracked internally by the gateway)
            else:
                score = 5.0  # No criteria defined

        elif eval_cfg.method == EvalScoringMethod.RULE_BASED:
            rule_score, found_req, missing_req, found_forbidden = self._rule_judge.evaluate(
                agent_response,
                eval_cfg.required_elements,
                eval_cfg.forbidden_elements,
            )
            score = rule_score

        elif eval_cfg.method == EvalScoringMethod.COMPOSITE:
            judge_feedback, score, found_req, missing_req, found_forbidden = (
                await self._composite_judge.evaluate(
                    agent_domain=agent.identity.domain.value,
                    task_description=task.description,
                    input_message=task.input.message,
                    agent_response=agent_response,
                    criteria=eval_cfg.judge_criteria,
                    required_elements=eval_cfg.required_elements,
                    forbidden_elements=eval_cfg.forbidden_elements,
                )
            )

        else:
            score = 5.0  # Human evaluation placeholder

        return TaskResult(
            task_id=task.id,
            agent_id=agent_id,
            score=round(min(10.0, max(0.0, score)), 1),
            response=agent_response,
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            judge_feedback=judge_feedback,
            required_elements_found=found_req,
            required_elements_missing=missing_req,
            forbidden_elements_found=found_forbidden,
        )

    async def run_batch(
        self,
        agent: AgentGenome,
        tasks: list[EvalTask],
    ) -> list[TaskResult]:
        """Run multiple tasks against a single agent sequentially.

        Args:
            agent: The agent to evaluate.
            tasks: List of tasks to run.

        Returns:
            List of TaskResults.
        """
        results: list[TaskResult] = []
        for task in tasks:
            logger.info(f"  Running task: {task.id} ({task.difficulty.value})")
            result = await self.run_task(agent, task)
            results.append(result)
            logger.info(f"  Score: {result.score}/10 | Tokens: {result.tokens_used} | ${result.cost_usd:.4f}")
        return results
