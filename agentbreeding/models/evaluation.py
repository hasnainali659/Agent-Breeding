"""Evaluation arena models — tasks, results, fitness scoring."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class TaskDifficulty(str, Enum):
    """Difficulty level of an evaluation task."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvalScoringMethod(str, Enum):
    """How an evaluation task is scored."""

    LLM_JUDGE = "llm_judge"
    RULE_BASED = "rule_based"
    HUMAN = "human"
    COMPOSITE = "composite"


# ─── Evaluation task definition ──────────────────────────────────────

class JudgeCriterion(BaseModel):
    """A single criterion for LLM-as-judge evaluation."""

    name: str
    description: str
    weight: float = Field(ge=0.0, le=1.0)


class TaskInput(BaseModel):
    """Input that the agent receives during evaluation."""

    message: str = Field(description="The user message or query")
    context: dict[str, str] = Field(
        default_factory=dict, description="Additional context (channel, customer_type, etc.)"
    )


class EvalTask(BaseModel):
    """A single evaluation task definition.

    Evaluation tasks are defined in YAML and used to score agents
    on specific capabilities.
    """

    id: str = Field(description="Unique task identifier")
    domain: str = Field(description="Which domain this task belongs to")
    difficulty: TaskDifficulty = Field(default=TaskDifficulty.MEDIUM)
    description: str = Field(default="")

    input: TaskInput
    evaluation: TaskEvalConfig

    # Optional: gold reference for comparison
    gold_response: str | None = Field(
        default=None, description="Reference 'ideal' response"
    )


class TaskEvalConfig(BaseModel):
    """How to evaluate an agent's response to a task."""

    method: EvalScoringMethod = Field(default=EvalScoringMethod.LLM_JUDGE)

    # For LLM judge
    judge_criteria: list[JudgeCriterion] = Field(default_factory=list)

    # For rule-based
    required_elements: list[str] = Field(
        default_factory=list, description="Elements that must be present in the response"
    )
    forbidden_elements: list[str] = Field(
        default_factory=list, description="Elements that must NOT appear in the response"
    )

    @model_validator(mode="after")
    def validate_criteria_weights(self) -> TaskEvalConfig:
        if self.judge_criteria:
            total = sum(c.weight for c in self.judge_criteria)
            if abs(total - 1.0) > 0.01:
                raise ValueError(
                    f"Judge criteria weights must sum to 1.0, got {total:.2f}"
                )
        return self


# Resolve forward reference
EvalTask.model_rebuild()


# ─── Task result ─────────────────────────────────────────────────────

class CriterionScore(BaseModel):
    """Score for a single evaluation criterion."""

    name: str
    score: float = Field(ge=0.0, le=10.0)
    justification: str = Field(default="")


class JudgeFeedback(BaseModel):
    """Structured feedback from the LLM judge."""

    scores: list[CriterionScore] = Field(default_factory=list)
    overall: float = Field(ge=0.0, le=10.0)
    strength: str = Field(default="")
    weakness: str = Field(default="")
    suggestion: str = Field(default="")


class TaskResult(BaseModel):
    """Result of running a single evaluation task on an agent."""

    task_id: str
    agent_id: str
    score: float = Field(ge=0.0, le=10.0, description="Overall task score (0-10)")
    response: str = Field(description="The agent's actual response")
    tokens_used: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)
    judge_feedback: JudgeFeedback | None = Field(default=None)

    # Rule-based scoring details
    required_elements_found: list[str] = Field(default_factory=list)
    required_elements_missing: list[str] = Field(default_factory=list)
    forbidden_elements_found: list[str] = Field(default_factory=list)

    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ─── Fitness score ───────────────────────────────────────────────────

class FitnessBreakdown(BaseModel):
    """Detailed breakdown of fitness sub-scores."""

    quality: float = Field(default=0.0, ge=0.0, le=1.0, description="LLM judge average")
    accuracy: float = Field(default=0.0, ge=0.0, le=1.0, description="Factual correctness")
    efficiency: float = Field(default=0.0, ge=0.0, le=1.0, description="Token efficiency")
    tool_usage: float = Field(default=0.0, ge=0.0, le=1.0, description="Correct tool selection")
    consistency: float = Field(default=0.0, ge=0.0, le=1.0, description="Response consistency")


class FitnessScore(BaseModel):
    """Composite fitness score for agent ranking.

    Range: 0.0 to 1.0 (higher = better).
    """

    agent_id: str
    overall: float = Field(ge=0.0, le=1.0, description="Weighted composite score")
    breakdown: FitnessBreakdown = Field(default_factory=FitnessBreakdown)
    tasks_completed: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    epoch: int | None = Field(default=None, description="Evolution epoch this score was calculated in")
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ─── Eval run (batch) ───────────────────────────────────────────────

class EvalRun(BaseModel):
    """A batch evaluation run across one or more agents."""

    run_id: str
    agent_ids: list[str]
    task_suite: str = Field(description="Name of the task suite used")
    task_count: int = Field(default=0, ge=0)
    results: list[TaskResult] = Field(default_factory=list)
    fitness_scores: list[FitnessScore] = Field(default_factory=list)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    total_tokens: int = Field(default=0, ge=0)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = Field(default=None)
    org_id: str | None = Field(default=None)
