"""Evaluation Arena — top-level orchestrator for evaluating and comparing agents.

Runs evaluation suites across agents, calculates fitness, persists results,
and provides head-to-head comparisons.
"""

from __future__ import annotations

from datetime import datetime, timezone

from agentbreeding.core.database import AgentRepository, EvalRepository, Database
from agentbreeding.core.registry import AgentRegistry
from agentbreeding.evaluation.fitness import FitnessCalculator
from agentbreeding.evaluation.runner import EvalRunner
from agentbreeding.evaluation.task_loader import load_task_suite
from agentbreeding.models.evaluation import EvalRun, EvalTask, FitnessScore, TaskResult
from agentbreeding.models.genome import AgentGenome
from agentbreeding.utils.id_generator import generate_run_id
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.arena")


class EvalArena:
    """Top-level evaluation orchestrator.

    Runs evaluation suites across one or more agents, calculates fitness
    scores, and stores results.
    """

    def __init__(
        self,
        registry: AgentRegistry | None = None,
        runner: EvalRunner | None = None,
        fitness: FitnessCalculator | None = None,
        eval_repo: EvalRepository | None = None,
    ):
        self._registry = registry or AgentRegistry()
        self._runner = runner or EvalRunner()
        self._fitness = fitness or FitnessCalculator()
        self._eval_repo = eval_repo or EvalRepository()

    async def evaluate(
        self,
        agent_ids: list[str],
        task_suite: str = "quick",
        epoch: int | None = None,
        org_id: str | None = None,
    ) -> EvalRun:
        """Run an evaluation suite across one or more agents.

        Args:
            agent_ids: List of agent IDs to evaluate.
            task_suite: Name of the task suite (e.g., "all", "sales_standard", "quick").
            epoch: Optional evolution epoch number.
            org_id: Organization ID.

        Returns:
            EvalRun with all results and fitness scores.
        """
        run_id = generate_run_id()
        tasks = load_task_suite(task_suite)

        if not tasks:
            logger.warning(f"No tasks found for suite: {task_suite}")
            return EvalRun(
                run_id=run_id,
                agent_ids=agent_ids,
                task_suite=task_suite,
                org_id=org_id,
            )

        logger.info(f"Starting evaluation run {run_id}: {len(agent_ids)} agents x {len(tasks)} tasks")

        all_results: list[TaskResult] = []
        fitness_scores: list[FitnessScore] = []

        for agent_id in agent_ids:
            logger.info(f"Evaluating agent: {agent_id}")
            try:
                agent = await self._registry.get(agent_id)
            except Exception as e:
                logger.warning(f"Agent {agent_id} not found, skipping: {e}")
                continue

            # Run all tasks for this agent
            agent_results = await self._runner.run_batch(agent, tasks)
            all_results.extend(agent_results)

            # Calculate fitness
            fitness = self._fitness.calculate(agent_id, agent_results, epoch=epoch)
            fitness_scores.append(fitness)

            # Update agent's fitness score in registry
            try:
                await self._registry.update_fitness(agent_id, fitness.overall)
            except Exception:
                pass  # Non-critical

            logger.info(
                f"Agent {agent.identity.name}: fitness={fitness.overall:.3f} "
                f"({fitness.tasks_completed} tasks, ${fitness.total_cost_usd:.4f})"
            )

            # Persist eval result
            try:
                await self._eval_repo.insert({
                    "agent_id": agent_id,
                    "org_id": org_id,
                    "epoch": epoch,
                    "fitness_score": fitness.overall,
                    "breakdown": fitness.breakdown.model_dump(),
                    "task_results": [r.model_dump(mode="json") for r in agent_results],
                    "total_cost_usd": fitness.total_cost_usd,
                    "total_tokens": fitness.total_tokens,
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                })
            except Exception:
                pass  # Non-critical

        # Build run summary
        run = EvalRun(
            run_id=run_id,
            agent_ids=agent_ids,
            task_suite=task_suite,
            task_count=len(tasks),
            results=all_results,
            fitness_scores=fitness_scores,
            total_cost_usd=round(sum(r.cost_usd for r in all_results), 6),
            total_tokens=sum(r.tokens_used for r in all_results),
            started_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            org_id=org_id,
        )

        logger.info(
            f"Evaluation complete: {len(all_results)} task results, "
            f"${run.total_cost_usd:.4f} total cost"
        )

        return run

    async def compare(
        self,
        agent_a_id: str,
        agent_b_id: str,
        task_suite: str = "quick",
    ) -> dict:
        """Head-to-head comparison of two agents.

        Runs both agents on the same tasks and compares scores.

        Args:
            agent_a_id: First agent ID.
            agent_b_id: Second agent ID.
            task_suite: Task suite to use.

        Returns:
            Comparison dict with per-task and overall results.
        """
        run = await self.evaluate([agent_a_id, agent_b_id], task_suite)

        results_a = [r for r in run.results if r.agent_id == agent_a_id]
        results_b = [r for r in run.results if r.agent_id == agent_b_id]

        fitness_a = next((f for f in run.fitness_scores if f.agent_id == agent_a_id), None)
        fitness_b = next((f for f in run.fitness_scores if f.agent_id == agent_b_id), None)

        # Per-task comparison
        task_comparisons: list[dict] = []
        for ra in results_a:
            rb = next((r for r in results_b if r.task_id == ra.task_id), None)
            if rb:
                task_comparisons.append({
                    "task_id": ra.task_id,
                    "agent_a_score": ra.score,
                    "agent_b_score": rb.score,
                    "winner": agent_a_id if ra.score > rb.score else (
                        agent_b_id if rb.score > ra.score else "tie"
                    ),
                    "delta": round(ra.score - rb.score, 1),
                })

        wins_a = sum(1 for t in task_comparisons if t["winner"] == agent_a_id)
        wins_b = sum(1 for t in task_comparisons if t["winner"] == agent_b_id)
        ties = sum(1 for t in task_comparisons if t["winner"] == "tie")

        return {
            "agent_a_id": agent_a_id,
            "agent_b_id": agent_b_id,
            "fitness_a": fitness_a.overall if fitness_a else 0.0,
            "fitness_b": fitness_b.overall if fitness_b else 0.0,
            "overall_winner": agent_a_id if (fitness_a and fitness_b and fitness_a.overall > fitness_b.overall) else agent_b_id,
            "task_comparisons": task_comparisons,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "total_tasks": len(task_comparisons),
        }
