"""Mutation Breeder — single-parent variation.

Creates a variant of one parent with controlled random changes.
Useful for exploring variations of high-performing agents.
"""

from __future__ import annotations

import random
from copy import deepcopy
from datetime import datetime, timezone

from agentbreeding.models.breeding import (
    BreedingResult,
    MutationConfig,
    MutationRecord,
    MutationType,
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


# Mutation type definitions with probabilities
MUTATION_DEFS: dict[MutationType, float] = {
    MutationType.PERSONALITY_DRIFT: 0.30,
    MutationType.TEMPERATURE_SHIFT: 0.20,
    MutationType.PROMPT_REWRITE: 0.15,
    MutationType.TOOL_MUTATION: 0.10,
    MutationType.CAPABILITY_SHIFT: 0.10,
    MutationType.RULE_MUTATION: 0.10,
    MutationType.MODEL_SWAP: 0.05,
}


class MutationBreeder:
    """Creates variants from a single parent with random mutations.

    Each mutation type has a base probability that's scaled by the mutation_rate.
    """

    async def breed(
        self,
        parent: AgentGenome,
        config: MutationConfig,
    ) -> tuple[AgentGenome, BreedingResult]:
        """Create a mutated variant of the parent.

        Args:
            parent: Parent genome to mutate.
            config: Mutation configuration.

        Returns:
            Tuple of (mutant AgentGenome, BreedingResult record).
        """
        rng = random.Random(config.mutation_seed)
        mutations: list[MutationRecord] = []

        # Deep copy parent genome data
        offspring_id = generate_agent_id()
        generation = parent.versioning.generation + 1
        offspring_name = generate_offspring_name(parent.identity.name, None, generation)

        # Start with parent's values
        personality = parent.personality.model_copy(deep=True)
        llm = parent.llm.model_copy(deep=True)
        capabilities = parent.capabilities.model_copy(deep=True)
        tools = [t.model_copy(deep=True) for t in parent.tools]
        rules = parent.rules.model_copy(deep=True)
        system_prompt = parent.system_prompt

        # Determine which mutations to apply
        allowed = set(config.allowed_mutations) if config.allowed_mutations else set(MUTATION_DEFS.keys())

        for mut_type, base_prob in MUTATION_DEFS.items():
            if mut_type not in allowed:
                continue

            # Scale probability by mutation rate
            prob = base_prob * (config.mutation_rate / 0.15)  # Normalized to default rate
            prob = min(prob, 0.8)  # Cap at 80%

            if rng.random() < prob:
                record = self._apply_mutation(
                    mut_type, personality, llm, capabilities, tools, rules, rng,
                )
                if record:
                    mutations.append(record)

        # Build offspring genome
        offspring = AgentGenome(
            identity=Identity(
                agent_id=offspring_id,
                name=offspring_name,
                avatar=parent.identity.avatar,
                description=f"Mutant of {parent.identity.name} (G{generation})",
                domain=parent.identity.domain,
                tags=parent.identity.tags.copy(),
            ),
            versioning=Versioning(
                version="1.0.0",
                generation=generation,
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            ),
            lineage=Lineage(
                parents=[parent.identity.agent_id],
                breeding_method=BreedingMethod.MUTATION,
                dominant_parent=parent.identity.agent_id,
                mutation_rate=config.mutation_rate,
                mutation_seed=config.mutation_seed,
                lineage_depth=generation,
            ),
            llm=llm,
            system_prompt=system_prompt,
            personality=personality,
            capabilities=capabilities,
            tools=tools,
            knowledge=[kb.model_copy(deep=True) for kb in parent.knowledge],
            rules=rules,
            triggers=[t.model_copy(deep=True) for t in parent.triggers],
            evaluation=parent.evaluation.model_copy(deep=True),
            budget=Budget(),
            breeding=BreedingPreferences(
                breedable=True,
                compatible_domains=parent.breeding.compatible_domains.copy(),
            ),
            status=AgentStatus.DRAFT,
        )

        result = BreedingResult(
            offspring_id=offspring_id,
            parent_ids=[parent.identity.agent_id],
            method="mutation",
            strategy=None,
            dominant_parent=parent.identity.agent_id,
            mutation_rate=config.mutation_rate,
            mutation_seed=config.mutation_seed,
            mutations_applied=mutations,
            generation=generation,
        )

        return offspring, result

    def _apply_mutation(
        self,
        mut_type: MutationType,
        personality: object,
        llm: object,
        capabilities: object,
        tools: list,
        rules: object,
        rng: random.Random,
    ) -> MutationRecord | None:
        """Apply a single mutation and return a record."""

        if mut_type == MutationType.PERSONALITY_DRIFT:
            return self._mutate_personality(personality, rng)
        elif mut_type == MutationType.TEMPERATURE_SHIFT:
            return self._mutate_temperature(llm, rng)
        elif mut_type == MutationType.CAPABILITY_SHIFT:
            return self._mutate_capabilities(capabilities, rng)
        elif mut_type == MutationType.RULE_MUTATION:
            return self._mutate_rules(rules, rng)
        elif mut_type == MutationType.MODEL_SWAP:
            return self._mutate_model(llm, rng)
        return None

    def _mutate_personality(self, personality: object, rng: random.Random) -> MutationRecord:
        """Shift 1-3 personality traits by +/-0.05 to 0.15."""
        traits = [
            "warmth", "formality", "humor", "verbosity",
            "assertiveness", "creativity", "analytical", "risk_tolerance",
            "empathy", "persistence", "urgency", "autonomy",
        ]
        num_traits = rng.randint(1, 3)
        selected = rng.sample(traits, min(num_traits, len(traits)))

        details: list[str] = []
        for trait in selected:
            delta = rng.uniform(-0.15, 0.15)
            old_val = getattr(personality, trait)
            new_val = max(0.0, min(1.0, round(old_val + delta, 3)))
            object.__setattr__(personality, trait, new_val)
            details.append(f"{trait}: {old_val:.2f} -> {new_val:.2f}")

        return MutationRecord(
            type=MutationType.PERSONALITY_DRIFT,
            trait=", ".join(selected),
            delta=None,
            detail="; ".join(details),
        )

    def _mutate_temperature(self, llm: object, rng: random.Random) -> MutationRecord:
        """Adjust LLM temperature by +/-0.05."""
        delta = rng.uniform(-0.05, 0.05)
        old_val = llm.temperature  # type: ignore
        new_val = max(0.0, min(2.0, round(old_val + delta, 2)))
        object.__setattr__(llm, "temperature", new_val)

        return MutationRecord(
            type=MutationType.TEMPERATURE_SHIFT,
            trait="temperature",
            delta=round(delta, 3),
            detail=f"temperature: {old_val:.2f} -> {new_val:.2f}",
        )

    def _mutate_capabilities(self, capabilities: object, rng: random.Random) -> MutationRecord:
        """Promote one secondary->primary or demote one primary->secondary."""
        caps = capabilities  # type: ignore
        if caps.secondary and rng.random() < 0.5:
            # Promote: secondary -> primary
            if len(caps.primary) < 10:
                promoted = rng.choice(caps.secondary)
                caps.secondary.remove(promoted)
                caps.primary.append(promoted)
                return MutationRecord(
                    type=MutationType.CAPABILITY_SHIFT,
                    action="promoted",
                    detail=f"Promoted '{promoted}' from secondary to primary",
                )
        if caps.primary and len(caps.primary) > 1:
            # Demote: primary -> secondary
            demoted = rng.choice(caps.primary)
            caps.primary.remove(demoted)
            caps.secondary.insert(0, demoted)
            return MutationRecord(
                type=MutationType.CAPABILITY_SHIFT,
                action="demoted",
                detail=f"Demoted '{demoted}' from primary to secondary",
            )
        return MutationRecord(
            type=MutationType.CAPABILITY_SHIFT,
            detail="No capability change (constraints prevented it)",
        )

    def _mutate_rules(self, rules: object, rng: random.Random) -> MutationRecord:
        """Add a new soft rule or relax an existing one."""
        r = rules  # type: ignore
        new_rules = [
            "Respond in a more conversational tone when appropriate",
            "Include relevant examples when explaining concepts",
            "Ask clarifying questions before making assumptions",
            "Summarize key points at the end of long responses",
            "Use structured formatting (bullets, headers) for complex answers",
        ]
        if rng.random() < 0.6 and new_rules:
            added = rng.choice(new_rules)
            if added not in r.soft_rules:
                r.soft_rules.append(added)
                return MutationRecord(
                    type=MutationType.RULE_MUTATION,
                    action="added",
                    detail=f"Added soft rule: '{added}'",
                )
        elif r.soft_rules:
            removed = rng.choice(r.soft_rules)
            r.soft_rules.remove(removed)
            return MutationRecord(
                type=MutationType.RULE_MUTATION,
                action="relaxed",
                detail=f"Relaxed soft rule: '{removed}'",
            )
        return MutationRecord(
            type=MutationType.RULE_MUTATION,
            detail="No rule change applied",
        )

    def _mutate_model(self, llm: object, rng: random.Random) -> MutationRecord:
        """Swap to a different LLM model."""
        models = [
            "claude-sonnet-4-5-20250514", "gpt-4o", "deepseek-chat",
            "gemini/gemini-2.0-flash", "gpt-4o-mini",
        ]
        current = llm.primary_model  # type: ignore
        candidates = [m for m in models if m != current]
        if candidates:
            new_model = rng.choice(candidates)
            object.__setattr__(llm, "primary_model", new_model)
            return MutationRecord(
                type=MutationType.MODEL_SWAP,
                detail=f"Model swapped: {current} -> {new_model}",
            )
        return MutationRecord(
            type=MutationType.MODEL_SWAP,
            detail="No model swap (no alternatives)",
        )
