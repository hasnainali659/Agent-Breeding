"""Conflict Resolver — handles rule merging, deduplication, and contradiction detection.

When two parent agents have conflicting rules, capabilities, or settings,
this module resolves the conflicts according to defined strategies.
"""

from __future__ import annotations

from agentbreeding.models.genome import EvalMetric, EvaluationConfig, Rules, Trigger


# ─── Rule Merging ─────────────────────────────────────────────────────


def merge_rules(
    parent_a: Rules,
    parent_b: Rules,
    dominant: str = "parent_a",
) -> tuple[Rules, list[str]]:
    """Merge behavioral rules from two parents.

    Strategy:
    - hard_rules: Union ALL (safety-critical, never remove)
    - soft_rules: Union + dedup (dominant parent wins conflicts)
    - guardrails: Union ALL

    Args:
        parent_a: First parent's rules.
        parent_b: Second parent's rules.
        dominant: Which parent wins soft rule conflicts.

    Returns:
        Tuple of (merged Rules, list of detected conflicts).
    """
    conflicts: list[str] = []

    # Hard rules: union all, dedup by exact text
    hard_rules = _dedup_strings(parent_a.hard_rules + parent_b.hard_rules)

    # Soft rules: union + dedup, check for contradictions
    all_soft = parent_a.soft_rules + parent_b.soft_rules
    soft_rules = _dedup_strings(all_soft)

    # Detect potential contradictions in soft rules
    contradictions = _detect_contradictions(parent_a.soft_rules, parent_b.soft_rules)
    if contradictions:
        for c in contradictions:
            conflicts.append(f"Soft rule conflict: {c}")
        # Dominant parent's version wins
        if dominant == "parent_a":
            dom_rules, sub_rules = parent_a.soft_rules, parent_b.soft_rules
        else:
            dom_rules, sub_rules = parent_b.soft_rules, parent_a.soft_rules
        # Keep dominant's rules, add non-conflicting from submissive
        soft_rules = list(dom_rules)
        for rule in sub_rules:
            if rule not in soft_rules and not _is_contradicted(rule, dom_rules):
                soft_rules.append(rule)

    # Guardrails: union all
    guardrails = _dedup_strings(parent_a.guardrails + parent_b.guardrails)

    return Rules(
        hard_rules=hard_rules,
        soft_rules=soft_rules,
        guardrails=guardrails,
    ), conflicts


# ─── Trigger Merging ──────────────────────────────────────────────────


def merge_triggers(
    parent_a_triggers: list[Trigger],
    parent_b_triggers: list[Trigger],
) -> list[Trigger]:
    """Merge triggers from two parents. Dedup by event+action combination."""
    seen: set[str] = set()
    merged: list[Trigger] = []

    for trigger in parent_a_triggers + parent_b_triggers:
        key = f"{trigger.event}::{trigger.action}"
        if key not in seen:
            seen.add(key)
            merged.append(trigger.model_copy(deep=True))

    return merged


# ─── Evaluation Config Merging ────────────────────────────────────────


def merge_evaluation(
    parent_a: EvaluationConfig,
    parent_b: EvaluationConfig,
) -> EvaluationConfig:
    """Merge evaluation configs. Average targets, union custom tasks."""
    # Merge metrics: match by name, average targets and weights
    metric_map: dict[str, dict[str, float]] = {}
    for m in parent_a.metrics:
        metric_map[m.name] = {"weight": m.weight, "target": m.target, "count": 1}
    for m in parent_b.metrics:
        if m.name in metric_map:
            entry = metric_map[m.name]
            entry["weight"] = (entry["weight"] + m.weight) / 2
            entry["target"] = (entry["target"] + m.target) / 2
            entry["count"] += 1
        else:
            metric_map[m.name] = {"weight": m.weight, "target": m.target, "count": 1}

    # Normalize weights to sum to 1.0
    metrics: list[EvalMetric] = []
    total_weight = sum(v["weight"] for v in metric_map.values())
    if total_weight > 0:
        for name, vals in metric_map.items():
            metrics.append(EvalMetric(
                name=name,
                weight=round(vals["weight"] / total_weight, 3),
                target=round(vals["target"], 2),
            ))

    # Adjust for floating point: make weights sum exactly to 1.0
    if metrics:
        diff = 1.0 - sum(m.weight for m in metrics)
        metrics[0].weight = round(metrics[0].weight + diff, 3)

    # Union custom tasks by ID
    task_map = {}
    for task in (parent_a.custom_tasks + parent_b.custom_tasks):
        if task.id not in task_map:
            task_map[task.id] = task.model_copy(deep=True)

    return EvaluationConfig(
        metrics=metrics,
        custom_tasks=list(task_map.values()),
    )


# ─── Internal helpers ─────────────────────────────────────────────────


def _dedup_strings(items: list[str]) -> list[str]:
    """Remove exact duplicate strings while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = item.strip().lower()
        if normalized not in seen:
            seen.add(normalized)
            result.append(item)
    return result


def _detect_contradictions(rules_a: list[str], rules_b: list[str]) -> list[str]:
    """Detect potentially contradictory rules using keyword heuristics.

    This is a simple heuristic approach. Future versions could use
    semantic similarity via embeddings.
    """
    contradiction_pairs = [
        ("always", "never"),
        ("must", "must not"),
        ("require", "prohibit"),
        ("allow", "forbid"),
        ("increase", "decrease"),
        ("formal", "casual"),
        ("short", "detailed"),
        ("brief", "comprehensive"),
    ]

    contradictions: list[str] = []
    for rule_a in rules_a:
        for rule_b in rules_b:
            a_lower = rule_a.lower()
            b_lower = rule_b.lower()
            for pos, neg in contradiction_pairs:
                if (pos in a_lower and neg in b_lower) or (neg in a_lower and pos in b_lower):
                    # Check if they're about the same topic (share significant words)
                    a_words = set(a_lower.split()) - {"the", "a", "an", "to", "in", "for", "and", "or", "is", "be"}
                    b_words = set(b_lower.split()) - {"the", "a", "an", "to", "in", "for", "and", "or", "is", "be"}
                    overlap = a_words & b_words
                    if len(overlap) >= 2:  # Share at least 2 meaningful words
                        contradictions.append(f"'{rule_a}' vs '{rule_b}'")
                        break
    return contradictions


def _is_contradicted(rule: str, other_rules: list[str]) -> bool:
    """Check if a rule contradicts any rule in the given list."""
    return len(_detect_contradictions([rule], other_rules)) > 0
