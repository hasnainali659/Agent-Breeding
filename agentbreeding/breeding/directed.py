"""Directed Breeder — human-guided, maximum control.

The human explicitly maps each genome section to a parent.
Zero randomness (unless mutation_rate > 0), full control.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from agentbreeding.breeding.conflict_resolver import merge_evaluation, merge_rules, merge_triggers
from agentbreeding.breeding.prompt_merger import merge_prompts_template
from agentbreeding.breeding.trait_blender import (
    blend_personality,
    merge_capabilities,
    merge_knowledge,
    merge_llm_config,
    merge_tools,
)
from agentbreeding.models.breeding import BreedingResult, DirectedConfig, MutationRecord
from agentbreeding.models.genome import (
    AgentGenome,
    AgentStatus,
    BreedingMethod,
    BreedingPreferences,
    Budget,
    Identity,
    Lineage,
    Versioning,
)
from agentbreeding.utils.id_generator import generate_agent_id, generate_offspring_name


class DirectedBreeder:
    """Human-guided breeding with explicit trait mapping.

    trait_map values:
    - "parent_a": Take entirely from parent A
    - "parent_b": Take entirely from parent B
    - "blend": Weighted average (50/50)
    - "union": Combine from both parents
    """

    async def breed(
        self,
        parent_a: AgentGenome,
        parent_b: AgentGenome,
        config: DirectedConfig,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Breed with explicit human-directed trait mapping.

        Args:
            parent_a: First parent genome.
            parent_b: Second parent genome.
            config: Directed breeding configuration with trait_map.

        Returns:
            Tuple of (offspring AgentGenome, BreedingResult record).
        """
        rng = random.Random(config.mutation_seed) if config.mutation_rate > 0 else None
        tm = config.trait_map

        generation = max(parent_a.versioning.generation, parent_b.versioning.generation) + 1
        offspring_id = generate_agent_id()
        offspring_name = generate_offspring_name(
            parent_a.identity.name, parent_b.identity.name, generation,
        )

        # Helper to resolve source
        def pick(section: str, a_val: object, b_val: object) -> object:
            source = tm.get(section, "blend")
            if source == "parent_a":
                return a_val
            elif source == "parent_b":
                return b_val
            return None  # Needs special handling

        # 1. PERSONALITY
        ps = tm.get("personality", "blend")
        if ps == "parent_a":
            personality = parent_a.personality.model_copy(deep=True)
        elif ps == "parent_b":
            personality = parent_b.personality.model_copy(deep=True)
        else:  # blend
            personality = blend_personality(
                parent_a.personality, parent_b.personality,
                weight_a=0.5,
                mutation_rate=config.mutation_rate,
                rng=rng or random.Random(),
            )

        # Check for individual trait overrides (e.g., "personality.warmth": "parent_b")
        for key, source in tm.items():
            if key.startswith("personality."):
                trait_name = key.split(".", 1)[1]
                if source == "parent_a":
                    val = parent_a.personality.get_trait(trait_name)
                elif source == "parent_b":
                    val = parent_b.personality.get_trait(trait_name)
                else:
                    continue
                personality.set_trait(trait_name, val)

        # 2. SYSTEM PROMPT
        sp_source = tm.get("system_prompt", "blend")
        if sp_source == "parent_a":
            system_prompt = parent_a.system_prompt
        elif sp_source == "parent_b":
            system_prompt = parent_b.system_prompt
        else:
            system_prompt = merge_prompts_template(
                parent_a.system_prompt, parent_b.system_prompt,
                parent_a.identity.name, parent_b.identity.name,
                offspring_name,
            )

        # 3. CAPABILITIES
        cap_source = tm.get("capabilities", "union")
        if cap_source == "parent_a":
            capabilities = parent_a.capabilities.model_copy(deep=True)
        elif cap_source == "parent_b":
            capabilities = parent_b.capabilities.model_copy(deep=True)
        else:
            capabilities = merge_capabilities(
                parent_a.capabilities, parent_b.capabilities,
            )

        # 4. TOOLS
        tools_source = tm.get("tools", "union")
        if tools_source == "parent_a":
            tools = [t.model_copy(deep=True) for t in parent_a.tools]
        elif tools_source == "parent_b":
            tools = [t.model_copy(deep=True) for t in parent_b.tools]
        else:
            tools = merge_tools(parent_a.tools, parent_b.tools)

        # 5. KNOWLEDGE
        kb_source = tm.get("knowledge", "union")
        if kb_source == "parent_a":
            knowledge = [k.model_copy(deep=True) for k in parent_a.knowledge]
        elif kb_source == "parent_b":
            knowledge = [k.model_copy(deep=True) for k in parent_b.knowledge]
        else:
            knowledge = merge_knowledge(parent_a.knowledge, parent_b.knowledge)

        # 6. RULES
        rules_source = tm.get("rules", "union")
        conflicts: list[str] = []
        if rules_source == "parent_a":
            rules = parent_a.rules.model_copy(deep=True)
        elif rules_source == "parent_b":
            rules = parent_b.rules.model_copy(deep=True)
        else:
            rules, conflicts = merge_rules(parent_a.rules, parent_b.rules)

        # 7. LLM
        llm_source = tm.get("llm", "parent_a")
        if llm_source == "parent_a":
            llm = parent_a.llm.model_copy(deep=True)
        elif llm_source == "parent_b":
            llm = parent_b.llm.model_copy(deep=True)
        else:
            llm = merge_llm_config(parent_a.llm, parent_b.llm)

        # 8. EVALUATION
        eval_source = tm.get("evaluation", "blend")
        if eval_source == "parent_a":
            evaluation = parent_a.evaluation.model_copy(deep=True)
        elif eval_source == "parent_b":
            evaluation = parent_b.evaluation.model_copy(deep=True)
        else:
            evaluation = merge_evaluation(parent_a.evaluation, parent_b.evaluation)

        # 9. TRIGGERS
        trigger_source = tm.get("triggers", "union")
        if trigger_source == "parent_a":
            triggers = [t.model_copy(deep=True) for t in parent_a.triggers]
        elif trigger_source == "parent_b":
            triggers = [t.model_copy(deep=True) for t in parent_b.triggers]
        else:
            triggers = merge_triggers(parent_a.triggers, parent_b.triggers)

        # Build offspring
        dom_name = tm.get("identity_domain", "parent_a")
        dom_parent = parent_a if dom_name == "parent_a" else parent_b

        offspring = AgentGenome(
            identity=Identity(
                agent_id=offspring_id,
                name=offspring_name,
                avatar=dom_parent.identity.avatar,
                description=f"Directed hybrid of {parent_a.identity.name} and {parent_b.identity.name}.",
                domain=dom_parent.identity.domain,
                tags=list(set(parent_a.identity.tags + parent_b.identity.tags)),
            ),
            versioning=Versioning(version="1.0.0", generation=generation),
            lineage=Lineage(
                parents=[parent_a.identity.agent_id, parent_b.identity.agent_id],
                breeding_method=BreedingMethod.DIRECTED,
                mutation_rate=config.mutation_rate,
                mutation_seed=config.mutation_seed,
                lineage_depth=generation,
            ),
            llm=llm,
            system_prompt=system_prompt,
            personality=personality,
            capabilities=capabilities,
            tools=tools,
            knowledge=knowledge,
            rules=rules,
            triggers=triggers,
            evaluation=evaluation,
            budget=Budget(),
            breeding=BreedingPreferences(breedable=True),
            status=AgentStatus.DRAFT,
        )

        result = BreedingResult(
            offspring_id=offspring_id,
            parent_ids=[parent_a.identity.agent_id, parent_b.identity.agent_id],
            method="directed",
            strategy=str(tm),
            mutation_rate=config.mutation_rate,
            mutation_seed=config.mutation_seed,
            mutations_applied=[],
            generation=generation,
            conflicts_detected=conflicts,
        )

        return offspring, result
