"""Crossover Breeder — the primary breeding method.

Combines two parent genomes by mixing traits, like sexual reproduction.
Supports uniform, dominant, and selective strategies.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

from agentbreeding.breeding.conflict_resolver import (
    merge_evaluation,
    merge_rules,
    merge_triggers,
)
from agentbreeding.breeding.prompt_merger import merge_prompts_template
from agentbreeding.breeding.trait_blender import (
    blend_personality,
    merge_capabilities,
    merge_knowledge,
    merge_llm_config,
    merge_tools,
)
from agentbreeding.models.breeding import (
    BreedingResult,
    CrossoverConfig,
    MutationRecord,
)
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


class CrossoverBreeder:
    """Combines two parent genomes to produce offspring.

    Strategies:
    - uniform: Each trait randomly from either parent (50/50)
    - dominant: One parent's traits weighted higher (configurable)
    - selective: Specific traits manually assigned from each parent
    """

    async def breed(
        self,
        parent_a: AgentGenome,
        parent_b: AgentGenome,
        config: CrossoverConfig,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Breed two parents using crossover.

        Args:
            parent_a: First parent genome.
            parent_b: Second parent genome.
            config: Crossover configuration.

        Returns:
            Tuple of (offspring AgentGenome, BreedingResult record).
        """
        rng = random.Random(config.mutation_seed)

        # Determine dominance
        dominant_parent = config.dominant_parent or config.parent_a_id
        is_a_dominant = dominant_parent == parent_a.identity.agent_id

        if config.strategy.value == "uniform":
            weight_a = 0.5
        elif config.strategy.value == "dominant":
            weight_a = config.dominance_weight if is_a_dominant else (1.0 - config.dominance_weight)
        else:  # selective
            weight_a = 0.5  # Selective uses trait_overrides, not weights

        mutations: list[MutationRecord] = []

        # 1. PERSONALITY BLEND
        personality = blend_personality(
            parent_a.personality,
            parent_b.personality,
            weight_a=weight_a,
            mutation_rate=config.mutation_rate,
            rng=rng,
        )

        # 2. SYSTEM PROMPT MERGE (template-based by default)
        generation = max(parent_a.versioning.generation, parent_b.versioning.generation) + 1
        offspring_id = generate_agent_id()
        offspring_name = generate_offspring_name(
            parent_a.identity.name,
            parent_b.identity.name,
            generation,
        )

        system_prompt = merge_prompts_template(
            prompt_a=parent_a.system_prompt,
            prompt_b=parent_b.system_prompt,
            name_a=parent_a.identity.name,
            name_b=parent_b.identity.name,
            offspring_name=offspring_name,
            weight_a=weight_a,
        )

        # 3. CAPABILITIES MERGE
        dom_str = "parent_a" if is_a_dominant else "parent_b"
        capabilities = merge_capabilities(
            parent_a.capabilities,
            parent_b.capabilities,
            dominant=dom_str,
        )

        # 4. TOOLS MERGE
        tools = merge_tools(parent_a.tools, parent_b.tools)

        # 5. KNOWLEDGE MERGE
        knowledge = merge_knowledge(parent_a.knowledge, parent_b.knowledge)

        # 6. RULES MERGE
        rules, conflicts = merge_rules(
            parent_a.rules,
            parent_b.rules,
            dominant=dom_str,
        )

        # 7. LLM CONFIG
        llm = merge_llm_config(
            parent_a.llm,
            parent_b.llm,
            dominant=dom_str,
            weight_a=weight_a,
        )

        # 8. EVALUATION
        evaluation = merge_evaluation(parent_a.evaluation, parent_b.evaluation)

        # 9. TRIGGERS
        triggers = merge_triggers(parent_a.triggers, parent_b.triggers)

        # 10. BUILD OFFSPRING GENOME
        # Determine domain from dominant parent
        dom_genome = parent_a if is_a_dominant else parent_b
        offspring_desc = (
            f"Hybrid agent bred from {parent_a.identity.name} and {parent_b.identity.name}. "
            f"Combines {parent_a.identity.domain.value} and {parent_b.identity.domain.value} capabilities."
        )

        offspring = AgentGenome(
            identity=Identity(
                agent_id=offspring_id,
                name=offspring_name,
                avatar=dom_genome.identity.avatar,
                description=offspring_desc,
                domain=dom_genome.identity.domain,
                tags=list(set(parent_a.identity.tags + parent_b.identity.tags)),
            ),
            versioning=Versioning(
                version="1.0.0",
                generation=generation,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            ),
            lineage=Lineage(
                parents=[parent_a.identity.agent_id, parent_b.identity.agent_id],
                breeding_method=BreedingMethod.CROSSOVER,
                dominant_parent=dominant_parent,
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
            budget=Budget(),  # Fresh budget for offspring
            breeding=BreedingPreferences(
                breedable=True,
                compatible_domains=list(set(
                    parent_a.breeding.compatible_domains
                    + parent_b.breeding.compatible_domains
                )),
            ),
            status=AgentStatus.DRAFT,
        )

        # Build breeding result record
        result = BreedingResult(
            offspring_id=offspring_id,
            parent_ids=[parent_a.identity.agent_id, parent_b.identity.agent_id],
            method="crossover",
            strategy=config.strategy.value,
            dominant_parent=dominant_parent,
            dominance_weight=config.dominance_weight,
            mutation_rate=config.mutation_rate,
            mutation_seed=config.mutation_seed,
            mutations_applied=mutations,
            generation=generation,
            conflicts_detected=conflicts,
        )

        return offspring, result
