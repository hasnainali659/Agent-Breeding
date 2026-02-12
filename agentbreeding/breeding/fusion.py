"""Fusion Breeder — multi-parent merge (3-6 parents).

Combines N parent agents with weighted contributions into one super-agent.
Use sparingly for broad "generalist" agents.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from agentbreeding.breeding.conflict_resolver import merge_evaluation, merge_rules, merge_triggers
from agentbreeding.breeding.prompt_merger import merge_prompts_template
from agentbreeding.breeding.trait_blender import (
    blend_personality_multi,
    merge_knowledge,
    merge_tools,
)
from agentbreeding.models.breeding import BreedingResult, FusionConfig, MutationRecord
from agentbreeding.models.genome import (
    AgentGenome,
    AgentStatus,
    BreedingMethod,
    BreedingPreferences,
    Budget,
    Capabilities,
    Identity,
    LLMConfig,
    Lineage,
    Versioning,
)
from agentbreeding.utils.id_generator import generate_agent_id


class FusionBreeder:
    """Merges 3+ parent agents with weighted contributions."""

    async def breed(
        self,
        parents: list[AgentGenome],
        config: FusionConfig,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Fuse multiple parents into one offspring.

        Args:
            parents: List of parent genomes (3-6).
            config: Fusion configuration with weights.

        Returns:
            Tuple of (offspring AgentGenome, BreedingResult record).
        """
        rng = random.Random(config.mutation_seed)

        # Sort parents by weight (highest first = most dominant)
        parent_weight = list(zip(parents, config.weights))
        parent_weight.sort(key=lambda x: x[1], reverse=True)
        parents_sorted = [p for p, _ in parent_weight]
        weights_sorted = [w for _, w in parent_weight]

        dominant = parents_sorted[0]
        generation = max(p.versioning.generation for p in parents) + 1
        offspring_id = generate_agent_id()

        parent_names = [p.identity.name for p in parents_sorted]
        short_names = "-".join(n.split()[0][:6] for n in parent_names[:3])
        offspring_name = f"Fusion-{short_names}-G{generation}"

        # 1. PERSONALITY BLEND (multi-parent weighted)
        personality = blend_personality_multi(
            [p.personality for p in parents_sorted],
            weights_sorted,
            mutation_rate=config.mutation_rate,
            rng=rng,
        )

        # 2. SYSTEM PROMPT — merge top 2 parents via template, reference others
        system_prompt = merge_prompts_template(
            prompt_a=parents_sorted[0].system_prompt,
            prompt_b=parents_sorted[1].system_prompt,
            name_a=parents_sorted[0].identity.name,
            name_b=parents_sorted[1].identity.name,
            offspring_name=offspring_name,
            weight_a=weights_sorted[0] / (weights_sorted[0] + weights_sorted[1]),
        )
        # Append note about additional parents
        if len(parents_sorted) > 2:
            extra_names = ", ".join(p.identity.name for p in parents_sorted[2:])
            system_prompt += f"\n\nYou also inherit expertise from: {extra_names}."

        # 3. CAPABILITIES — progressive union from all parents
        all_primary: list[str] = []
        all_secondary: list[str] = []
        all_developing: list[str] = []
        seen: set[str] = set()
        for p in parents_sorted:
            for cap in p.capabilities.primary:
                if cap not in seen:
                    all_primary.append(cap)
                    seen.add(cap)
            for cap in p.capabilities.secondary:
                if cap not in seen:
                    all_secondary.append(cap)
                    seen.add(cap)
            for cap in p.capabilities.developing:
                if cap not in seen:
                    all_developing.append(cap)
                    seen.add(cap)

        # Enforce max 10 primary
        if len(all_primary) > 10:
            overflow = all_primary[10:]
            all_primary = all_primary[:10]
            all_secondary = overflow + all_secondary

        capabilities = Capabilities(
            primary=all_primary,
            secondary=all_secondary,
            developing=all_developing,
        )

        # 4. TOOLS — progressive merge
        merged_tools = parents_sorted[0].tools.copy()
        for p in parents_sorted[1:]:
            merged_tools = merge_tools(merged_tools, p.tools)

        # 5. KNOWLEDGE — union all
        merged_kb = parents_sorted[0].knowledge.copy()
        for p in parents_sorted[1:]:
            merged_kb = merge_knowledge(merged_kb, p.knowledge)

        # 6. RULES — progressive merge
        merged_rules = parents_sorted[0].rules.model_copy(deep=True)
        all_conflicts: list[str] = []
        for p in parents_sorted[1:]:
            merged_rules, conflicts = merge_rules(merged_rules, p.rules, dominant="parent_a")
            all_conflicts.extend(conflicts)

        # 7. TRIGGERS
        merged_triggers = parents_sorted[0].triggers.copy()
        for p in parents_sorted[1:]:
            merged_triggers = merge_triggers(merged_triggers, p.triggers)

        # 8. LLM — from most dominant parent
        llm = LLMConfig(
            primary_model=dominant.llm.primary_model,
            fallback_model=dominant.llm.fallback_model,
            temperature=round(sum(w * p.llm.temperature for p, w in parent_weight), 2),
            max_tokens=max(p.llm.max_tokens for p in parents),
            top_p=round(sum(w * p.llm.top_p for p, w in parent_weight), 2),
        )

        # 9. EVALUATION — progressive merge
        merged_eval = parents_sorted[0].evaluation.model_copy(deep=True)
        for p in parents_sorted[1:]:
            merged_eval = merge_evaluation(merged_eval, p.evaluation)

        # Build offspring
        all_tags: list[str] = []
        for p in parents:
            all_tags.extend(p.identity.tags)
        all_tags = list(set(all_tags))

        all_domains = list(set(p.identity.domain for p in parents))
        domain_str = ", ".join(d.value for d in all_domains)

        offspring = AgentGenome(
            identity=Identity(
                agent_id=offspring_id,
                name=offspring_name,
                avatar=dominant.identity.avatar,
                description=f"Fusion agent combining {len(parents)} parents across {domain_str}.",
                domain=dominant.identity.domain,
                tags=all_tags,
            ),
            versioning=Versioning(version="1.0.0", generation=generation),
            lineage=Lineage(
                parents=[p.identity.agent_id for p in parents],
                breeding_method=BreedingMethod.FUSION,
                dominant_parent=dominant.identity.agent_id,
                mutation_rate=config.mutation_rate,
                mutation_seed=config.mutation_seed,
                lineage_depth=generation,
            ),
            llm=llm,
            system_prompt=system_prompt,
            personality=personality,
            capabilities=capabilities,
            tools=merged_tools,
            knowledge=merged_kb,
            rules=merged_rules,
            triggers=merged_triggers,
            evaluation=merged_eval,
            budget=Budget(),
            breeding=BreedingPreferences(breedable=True),
            status=AgentStatus.DRAFT,
        )

        result = BreedingResult(
            offspring_id=offspring_id,
            parent_ids=[p.identity.agent_id for p in parents],
            method="fusion",
            dominant_parent=dominant.identity.agent_id,
            mutation_rate=config.mutation_rate,
            mutation_seed=config.mutation_seed,
            mutations_applied=[],
            generation=generation,
            conflicts_detected=all_conflicts,
        )

        return offspring, result
