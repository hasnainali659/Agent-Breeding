"""Trait Blender — merges personality traits, capabilities, tools, knowledge, and LLM configs.

All blending functions are pure (no side effects, no LLM calls).
Used by all breeding methods (crossover, mutation, fusion, directed).
"""

from __future__ import annotations

import random
from typing import Any

from agentbreeding.models.genome import (
    Capabilities,
    KnowledgeBase,
    LLMConfig,
    ModelRouting,
    PersonalityTraits,
    ToolConfig,
)


# ─── Personality Trait Blending ────────────────────────────────────────


def blend_personality(
    parent_a: PersonalityTraits,
    parent_b: PersonalityTraits,
    weight_a: float = 0.5,
    mutation_rate: float = 0.0,
    rng: random.Random | None = None,
) -> PersonalityTraits:
    """Blend personality traits from two parents using weighted average.

    For each trait:
        child_trait = (weight_a * a_trait) + ((1 - weight_a) * b_trait)
    Then optionally apply mutation: trait += uniform(-0.1, 0.1) with P(mutation_rate)
    All values clamped to [0.0, 1.0].

    Args:
        parent_a: First parent's personality.
        parent_b: Second parent's personality.
        weight_a: Weight for parent A (0.5 = equal, higher = A dominates).
        mutation_rate: Probability of mutating each trait.
        rng: Random number generator for reproducibility.

    Returns:
        Blended PersonalityTraits for the offspring.
    """
    rng = rng or random.Random()
    weight_b = 1.0 - weight_a

    builtin_traits = [
        "warmth", "formality", "humor", "verbosity",
        "assertiveness", "creativity", "analytical", "risk_tolerance",
        "empathy", "persistence", "urgency", "autonomy",
    ]

    blended: dict[str, Any] = {}
    for trait in builtin_traits:
        val_a = getattr(parent_a, trait)
        val_b = getattr(parent_b, trait)
        value = (weight_a * val_a) + (weight_b * val_b)

        # Apply mutation
        if mutation_rate > 0 and rng.random() < mutation_rate:
            value += rng.uniform(-0.15, 0.15)

        blended[trait] = max(0.0, min(1.0, round(value, 3)))

    # Merge custom traits
    all_custom_keys = set(parent_a.custom_traits.keys()) | set(parent_b.custom_traits.keys())
    custom: dict[str, float] = {}
    for key in all_custom_keys:
        val_a = parent_a.custom_traits.get(key, 0.5)
        val_b = parent_b.custom_traits.get(key, 0.5)
        value = (weight_a * val_a) + (weight_b * val_b)
        if mutation_rate > 0 and rng.random() < mutation_rate:
            value += rng.uniform(-0.15, 0.15)
        custom[key] = max(0.0, min(1.0, round(value, 3)))

    blended["custom_traits"] = custom
    return PersonalityTraits(**blended)


def blend_personality_multi(
    parents: list[PersonalityTraits],
    weights: list[float],
    mutation_rate: float = 0.0,
    rng: random.Random | None = None,
) -> PersonalityTraits:
    """Blend personality traits from N parents (for fusion breeding)."""
    rng = rng or random.Random()

    builtin_traits = [
        "warmth", "formality", "humor", "verbosity",
        "assertiveness", "creativity", "analytical", "risk_tolerance",
        "empathy", "persistence", "urgency", "autonomy",
    ]

    blended: dict[str, Any] = {}
    for trait in builtin_traits:
        value = sum(
            w * getattr(p, trait) for p, w in zip(parents, weights)
        )
        if mutation_rate > 0 and rng.random() < mutation_rate:
            value += rng.uniform(-0.15, 0.15)
        blended[trait] = max(0.0, min(1.0, round(value, 3)))

    # Custom traits: union all keys, weighted average
    all_keys: set[str] = set()
    for p in parents:
        all_keys |= set(p.custom_traits.keys())

    custom: dict[str, float] = {}
    for key in all_keys:
        value = sum(
            w * p.custom_traits.get(key, 0.5) for p, w in zip(parents, weights)
        )
        if mutation_rate > 0 and rng.random() < mutation_rate:
            value += rng.uniform(-0.15, 0.15)
        custom[key] = max(0.0, min(1.0, round(value, 3)))

    blended["custom_traits"] = custom
    return PersonalityTraits(**blended)


# ─── Capability Merging ───────────────────────────────────────────────


def merge_capabilities(
    parent_a: Capabilities,
    parent_b: Capabilities,
    dominant: str = "parent_a",
    max_primary: int = 10,
) -> Capabilities:
    """Merge capabilities from two parents.

    Strategy:
    - primary = union(a.primary, b.primary), dominant parent's first
    - secondary = union(a.secondary, b.secondary) - primary
    - developing = union(a.developing, b.developing) - primary - secondary
    - If primary exceeds max, overflow to secondary

    Args:
        parent_a: First parent's capabilities.
        parent_b: Second parent's capabilities.
        dominant: Which parent's primary caps take priority ("parent_a" or "parent_b").
        max_primary: Maximum primary capabilities allowed.

    Returns:
        Merged Capabilities.
    """
    if dominant == "parent_a":
        dom_caps, sub_caps = parent_a, parent_b
    else:
        dom_caps, sub_caps = parent_b, parent_a

    # Build primary: dominant parent's first, then other parent's unique ones
    primary: list[str] = list(dom_caps.primary)
    for cap in sub_caps.primary:
        if cap not in primary:
            primary.append(cap)

    # Enforce max, move overflow to secondary
    overflow: list[str] = []
    if len(primary) > max_primary:
        overflow = primary[max_primary:]
        primary = primary[:max_primary]

    # Build secondary: union minus what's in primary
    primary_set = set(primary)
    secondary: list[str] = list(overflow)
    for cap in list(dom_caps.secondary) + list(sub_caps.secondary):
        if cap not in primary_set and cap not in secondary:
            secondary.append(cap)

    # Build developing: union minus primary and secondary
    secondary_set = set(secondary)
    developing: list[str] = []
    for cap in list(dom_caps.developing) + list(sub_caps.developing):
        if cap not in primary_set and cap not in secondary_set and cap not in developing:
            developing.append(cap)

    return Capabilities(primary=primary, secondary=secondary, developing=developing)


# ─── Tool Merging ─────────────────────────────────────────────────────


def merge_tools(
    parent_a_tools: list[ToolConfig],
    parent_b_tools: list[ToolConfig],
    max_tools: int = 12,
) -> list[ToolConfig]:
    """Merge tools from two parents.

    Strategy: Union all tools, merge permissions per tool, take max rate limit.
    If over limit, keep tools that appear in both parents first.

    Args:
        parent_a_tools: First parent's tools.
        parent_b_tools: Second parent's tools.
        max_tools: Maximum tools allowed.

    Returns:
        Merged tool list.
    """
    tool_map: dict[str, ToolConfig] = {}

    # Add parent A tools
    for tool in parent_a_tools:
        tool_map[tool.id] = tool.model_copy(deep=True)

    # Merge parent B tools
    for tool in parent_b_tools:
        if tool.id in tool_map:
            existing = tool_map[tool.id]
            # Union permissions
            merged_perms = list(set(existing.permissions) | set(tool.permissions))
            # Max rate limit
            merged_rate = max(existing.rate_limit, tool.rate_limit)
            # Merge config (B overrides A for conflicts)
            merged_config = {**existing.config, **tool.config}
            tool_map[tool.id] = ToolConfig(
                id=tool.id,
                config=merged_config,
                permissions=merged_perms,
                rate_limit=merged_rate,
            )
        else:
            tool_map[tool.id] = tool.model_copy(deep=True)

    tools = list(tool_map.values())

    # If over limit, prioritize shared tools
    if len(tools) > max_tools:
        a_ids = {t.id for t in parent_a_tools}
        b_ids = {t.id for t in parent_b_tools}
        shared = a_ids & b_ids

        shared_tools = [t for t in tools if t.id in shared]
        unique_tools = [t for t in tools if t.id not in shared]
        tools = (shared_tools + unique_tools)[:max_tools]

    return tools


# ─── Knowledge Base Merging ───────────────────────────────────────────


def merge_knowledge(
    parent_a_kb: list[KnowledgeBase],
    parent_b_kb: list[KnowledgeBase],
) -> list[KnowledgeBase]:
    """Merge knowledge bases from two parents. Union with dedup by ID."""
    kb_map: dict[str, KnowledgeBase] = {}
    for kb in parent_a_kb:
        kb_map[kb.id] = kb.model_copy(deep=True)
    for kb in parent_b_kb:
        if kb.id not in kb_map:
            kb_map[kb.id] = kb.model_copy(deep=True)
    return list(kb_map.values())


# ─── LLM Config Merging ──────────────────────────────────────────────


def merge_llm_config(
    parent_a: LLMConfig,
    parent_b: LLMConfig,
    dominant: str = "parent_a",
    weight_a: float = 0.6,
) -> LLMConfig:
    """Merge LLM configurations.

    Strategy: Inherit model from dominant parent, average temperature.
    """
    dom = parent_a if dominant == "parent_a" else parent_b

    # Weighted average for temperature
    temp = (weight_a * parent_a.temperature) + ((1.0 - weight_a) * parent_b.temperature)
    temp = round(max(0.0, min(2.0, temp)), 2)

    # Union routing rules
    routing_map: dict[str, ModelRouting] = {}
    for r in parent_a.routing:
        routing_map[r.task_pattern] = r.model_copy(deep=True)
    for r in parent_b.routing:
        if r.task_pattern not in routing_map:
            routing_map[r.task_pattern] = r.model_copy(deep=True)

    return LLMConfig(
        primary_model=dom.primary_model,
        fallback_model=dom.fallback_model,
        temperature=temp,
        max_tokens=max(parent_a.max_tokens, parent_b.max_tokens),
        top_p=round((weight_a * parent_a.top_p) + ((1.0 - weight_a) * parent_b.top_p), 2),
        routing=list(routing_map.values()),
    )
