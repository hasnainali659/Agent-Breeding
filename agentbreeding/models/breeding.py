"""Breeding configuration and result models."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, model_validator


class BreedingStrategy(str, Enum):
    """Crossover strategy for combining parent genomes."""

    UNIFORM = "uniform"          # Each trait randomly from either parent (50/50)
    DOMINANT = "dominant"        # One parent's traits weighted higher
    SELECTIVE = "selective"      # Specific traits manually assigned per parent


class MutationType(str, Enum):
    """Types of mutations that can be applied to offspring."""

    PERSONALITY_DRIFT = "personality_drift"
    TEMPERATURE_SHIFT = "temperature_shift"
    PROMPT_REWRITE = "prompt_rewrite"
    TOOL_MUTATION = "tool_mutation"
    CAPABILITY_SHIFT = "capability_shift"
    RULE_MUTATION = "rule_mutation"
    MODEL_SWAP = "model_swap"
    RADICAL_REWRITE = "radical_rewrite"


class ConflictResolution(str, Enum):
    """Strategies for resolving conflicting traits from parents."""

    UNION_ALL = "union_all"
    DOMINANT_WINS = "dominant_wins"
    FLAG_HUMAN = "flag_human"
    AVERAGE = "average"
    UNION = "union"
    MINIMUM = "minimum"


# ─── Mutation tracking ──────────────────────────────────────────────

class MutationRecord(BaseModel):
    """Record of a single mutation applied during breeding."""

    type: MutationType
    trait: str | None = Field(default=None, description="Which trait was affected")
    action: str | None = Field(default=None, description="What was done (e.g., 'added', 'removed')")
    delta: float | None = Field(default=None, description="Numeric change applied")
    detail: str | None = Field(default=None, description="Human-readable description")


# ─── Breeding configurations ────────────────────────────────────────

class CrossoverConfig(BaseModel):
    """Configuration for crossover breeding of two parents."""

    parent_a_id: str
    parent_b_id: str
    strategy: BreedingStrategy = Field(default=BreedingStrategy.DOMINANT)
    dominant_parent: str | None = Field(
        default=None, description="Which parent dominates (defaults to parent_a)"
    )
    dominance_weight: float = Field(
        default=0.6, ge=0.5, le=0.95,
        description="How much the dominant parent contributes (0.5 = equal, 0.95 = near-clone)",
    )
    mutation_rate: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Probability of mutations in offspring"
    )
    mutation_seed: int | None = Field(
        default=None, description="Random seed for reproducible mutations"
    )
    trait_overrides: dict[str, str] | None = Field(
        default=None,
        description="For selective strategy: maps trait -> parent_id",
    )

    @model_validator(mode="after")
    def validate_dominant(self) -> CrossoverConfig:
        if self.dominant_parent is None:
            self.dominant_parent = self.parent_a_id
        if self.dominant_parent not in (self.parent_a_id, self.parent_b_id):
            raise ValueError("dominant_parent must be one of the two parent IDs")
        return self


class MutationConfig(BaseModel):
    """Configuration for mutation breeding (single parent variation)."""

    parent_id: str
    mutation_rate: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Probability of each mutation type"
    )
    mutation_seed: int | None = Field(default=None)
    allowed_mutations: list[MutationType] | None = Field(
        default=None, description="If set, only these mutation types are considered"
    )


class FusionConfig(BaseModel):
    """Configuration for multi-parent fusion breeding."""

    parent_ids: list[str] = Field(min_length=3, max_length=6)
    weights: list[float] = Field(
        min_length=3, max_length=6,
        description="Contribution weight per parent (must sum to 1.0)",
    )
    mutation_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    mutation_seed: int | None = Field(default=None)

    @model_validator(mode="after")
    def validate_weights(self) -> FusionConfig:
        if len(self.parent_ids) != len(self.weights):
            raise ValueError("parent_ids and weights must have the same length")
        total = sum(self.weights)
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total:.2f}")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise ValueError("Duplicate parent IDs are not allowed")
        return self


class DirectedConfig(BaseModel):
    """Configuration for human-guided directed breeding."""

    parent_a_id: str
    parent_b_id: str
    trait_map: dict[str, str] = Field(
        description=(
            "Maps each genome section to a source: "
            "'parent_a', 'parent_b', 'blend', or 'union'"
        ),
    )
    mutation_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    mutation_seed: int | None = Field(default=None)


# ─── Breeding result ────────────────────────────────────────────────

class BreedingResult(BaseModel):
    """Result of a breeding operation."""

    offspring_id: str = Field(description="ID of the newly created agent")
    parent_ids: list[str] = Field(description="IDs of all parents")
    method: str = Field(description="Breeding method used (crossover/mutation/fusion/directed)")
    strategy: str | None = Field(default=None, description="Specific strategy within method")
    dominant_parent: str | None = Field(default=None)
    dominance_weight: float | None = Field(default=None)
    mutation_rate: float = Field(default=0.0)
    mutation_seed: int | None = Field(default=None)
    mutations_applied: list[MutationRecord] = Field(default_factory=list)
    generation: int = Field(description="Generation number of the offspring")
    conflicts_detected: list[str] = Field(
        default_factory=list, description="Any trait conflicts that were resolved or flagged"
    )
    bred_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    org_id: str | None = Field(default=None)
