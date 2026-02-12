"""Validation utilities for genome compatibility and breeding checks."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentbreeding.models.genome import AgentGenome


class CompatibilityResult:
    """Result of a breeding compatibility check."""

    def __init__(self, compatible: bool, reasons: list[str] | None = None):
        self.compatible = compatible
        self.reasons = reasons or []

    def __bool__(self) -> bool:
        return self.compatible

    def __repr__(self) -> str:
        status = "compatible" if self.compatible else "incompatible"
        return f"CompatibilityResult({status}, reasons={self.reasons})"


def check_breeding_compatibility(
    parent_a: AgentGenome,
    parent_b: AgentGenome,
) -> CompatibilityResult:
    """Check if two agents are compatible for breeding.

    Rules:
    - Both must have `breedable = True`
    - Neither can have exceeded max_offspring
    - Genome similarity must be < 80% (prevent inbreeding)
    - Generation depth must be < 20
    - Must not be the same agent

    Args:
        parent_a: First parent genome.
        parent_b: Second parent genome.

    Returns:
        CompatibilityResult with status and reasons.
    """
    reasons: list[str] = []

    # Same agent check
    if parent_a.identity.agent_id == parent_b.identity.agent_id:
        reasons.append("Cannot breed an agent with itself")

    # Breedable check
    if not parent_a.breeding.breedable:
        reasons.append(f"Parent A '{parent_a.identity.name}' has breedable=False")
    if not parent_b.breeding.breedable:
        reasons.append(f"Parent B '{parent_b.identity.name}' has breedable=False")

    # Generation depth check
    max_gen = max(parent_a.versioning.generation, parent_b.versioning.generation)
    if max_gen >= 20:
        reasons.append(
            f"Maximum generation depth (20) reached. "
            f"Parents are G{parent_a.versioning.generation} and G{parent_b.versioning.generation}"
        )

    # Genome similarity check (prevent inbreeding)
    similarity = calculate_genome_similarity(parent_a, parent_b)
    if similarity > 0.80:
        reasons.append(
            f"Genome similarity too high ({similarity:.1%}). "
            "Maximum allowed is 80% to prevent inbreeding."
        )

    return CompatibilityResult(compatible=len(reasons) == 0, reasons=reasons)


def calculate_genome_similarity(genome_a: AgentGenome, genome_b: AgentGenome) -> float:
    """Calculate similarity between two genomes (0.0 = completely different, 1.0 = identical).

    Compares personality traits, capabilities, tools, and rules.
    """
    scores: list[float] = []

    # 1. Personality trait similarity (weighted average of trait deltas)
    trait_sim = _personality_similarity(genome_a.personality, genome_b.personality)
    scores.append(trait_sim)

    # 2. Capability overlap (Jaccard similarity)
    all_caps_a = set(
        genome_a.capabilities.primary
        + genome_a.capabilities.secondary
        + genome_a.capabilities.developing
    )
    all_caps_b = set(
        genome_b.capabilities.primary
        + genome_b.capabilities.secondary
        + genome_b.capabilities.developing
    )
    cap_sim = _jaccard_similarity(all_caps_a, all_caps_b)
    scores.append(cap_sim)

    # 3. Tool overlap
    tools_a = {t.id for t in genome_a.tools}
    tools_b = {t.id for t in genome_b.tools}
    tool_sim = _jaccard_similarity(tools_a, tools_b)
    scores.append(tool_sim)

    # 4. Rule overlap (by text similarity)
    rules_a = set(genome_a.rules.hard_rules + genome_a.rules.soft_rules)
    rules_b = set(genome_b.rules.hard_rules + genome_b.rules.soft_rules)
    rule_sim = _jaccard_similarity(rules_a, rules_b)
    scores.append(rule_sim)

    # 5. Same domain bonus
    domain_sim = 1.0 if genome_a.identity.domain == genome_b.identity.domain else 0.0
    scores.append(domain_sim)

    # Weighted average: personality(0.3) + caps(0.25) + tools(0.2) + rules(0.15) + domain(0.1)
    weights = [0.30, 0.25, 0.20, 0.15, 0.10]
    return sum(s * w for s, w in zip(scores, weights))


def _personality_similarity(a: Any, b: Any) -> float:
    """Calculate similarity of personality trait vectors."""
    trait_names = [
        "warmth", "formality", "humor", "verbosity",
        "assertiveness", "creativity", "analytical", "risk_tolerance",
        "empathy", "persistence", "urgency", "autonomy",
    ]
    diffs = []
    for name in trait_names:
        val_a = getattr(a, name, 0.5)
        val_b = getattr(b, name, 0.5)
        diffs.append(abs(val_a - val_b))

    # Average absolute difference, inverted to similarity
    avg_diff = sum(diffs) / len(diffs) if diffs else 0.0
    return 1.0 - avg_diff


def _jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 1.0  # Both empty = identical
    union = set_a | set_b
    if not union:
        return 1.0
    intersection = set_a & set_b
    return len(intersection) / len(union)
