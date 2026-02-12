"""Tests for the breeding engine — crossover, mutation, fusion, directed."""

import pytest

from agentbreeding.breeding.crossover import CrossoverBreeder
from agentbreeding.breeding.directed import DirectedBreeder
from agentbreeding.breeding.fusion import FusionBreeder
from agentbreeding.breeding.mutation import MutationBreeder
from agentbreeding.breeding.trait_blender import (
    blend_personality,
    blend_personality_multi,
    merge_capabilities,
    merge_knowledge,
    merge_llm_config,
    merge_tools,
)
from agentbreeding.breeding.conflict_resolver import merge_rules, merge_evaluation
from agentbreeding.models.breeding import (
    CrossoverConfig,
    DirectedConfig,
    FusionConfig,
    MutationConfig,
)
from agentbreeding.models.genome import (
    AgentDomain,
    AgentGenome,
    Capabilities,
    EvalMetric,
    EvaluationConfig,
    Identity,
    KnowledgeBase,
    KnowledgeType,
    LLMConfig,
    PersonalityTraits,
    Rules,
    ToolConfig,
)


# ─── Fixtures ──────────────────────────────────────────────────────────

def make_sales_agent() -> AgentGenome:
    return AgentGenome(
        identity=Identity(
            agent_id="sales-001", name="Sales Closer", domain=AgentDomain.SALES,
            tags=["sales", "b2c"],
        ),
        personality=PersonalityTraits(
            warmth=0.75, assertiveness=0.70, creativity=0.50, empathy=0.70,
        ),
        capabilities=Capabilities(
            primary=["closing", "negotiation", "lead_qualification"],
            secondary=["email_drafting", "follow_up"],
            developing=["upselling"],
        ),
        tools=[
            ToolConfig(id="crm", permissions=["read", "write"]),
            ToolConfig(id="email", permissions=["send", "read"]),
        ],
        knowledge=[
            KnowledgeBase(id="product_docs", type=KnowledgeType.VECTOR, source="col://products"),
        ],
        rules=Rules(
            hard_rules=["Never share internal pricing"],
            soft_rules=["Keep responses under 200 words"],
        ),
        llm=LLMConfig(primary_model="claude-sonnet-4-5-20250514", temperature=0.7),
        system_prompt="You are {name}, a sales agent.\n\nSALES METHODOLOGY:\n- Use SPIN selling\n- Lead with value",
        evaluation=EvaluationConfig(metrics=[
            EvalMetric(name="quality", weight=0.6, target=8.0),
            EvalMetric(name="accuracy", weight=0.4, target=0.9),
        ]),
    )


def make_marketing_agent() -> AgentGenome:
    return AgentGenome(
        identity=Identity(
            agent_id="marketing-001", name="Copywriter", domain=AgentDomain.MARKETING,
            tags=["marketing", "content"],
        ),
        personality=PersonalityTraits(
            warmth=0.65, assertiveness=0.55, creativity=0.90, empathy=0.65,
        ),
        capabilities=Capabilities(
            primary=["copywriting", "social_media", "brand_voice"],
            secondary=["seo_writing", "headline_generation"],
            developing=["video_scripting"],
        ),
        tools=[
            ToolConfig(id="social_api", permissions=["post", "read"]),
            ToolConfig(id="email", permissions=["send"]),
        ],
        knowledge=[
            KnowledgeBase(id="brand_guide", type=KnowledgeType.FILE, source="file://brand.pdf"),
        ],
        rules=Rules(
            hard_rules=["Never make false claims"],
            soft_rules=["Write at 6th-grade reading level"],
        ),
        llm=LLMConfig(primary_model="claude-sonnet-4-5-20250514", temperature=0.85),
        system_prompt="You are {name}, a marketing copywriter.\n\nCOPYWRITING PRINCIPLES:\n- Use AIDA framework\n- Every piece needs a CTA",
        evaluation=EvaluationConfig(metrics=[
            EvalMetric(name="quality", weight=0.5, target=8.5),
            EvalMetric(name="brand_alignment", weight=0.5, target=0.9),
        ]),
    )


def make_support_agent() -> AgentGenome:
    return AgentGenome(
        identity=Identity(
            agent_id="support-001", name="Help Desk", domain=AgentDomain.SUPPORT,
            tags=["support", "help-desk"],
        ),
        personality=PersonalityTraits(
            warmth=0.85, assertiveness=0.40, creativity=0.30, empathy=0.90,
        ),
        capabilities=Capabilities(
            primary=["troubleshooting", "ticket_management", "escalation"],
            secondary=["faq_answering"],
        ),
        llm=LLMConfig(primary_model="deepseek-chat", temperature=0.5),
        system_prompt="You are {name}, a support agent.",
    )


# ─── Trait Blender Tests ──────────────────────────────────────────────


class TestTraitBlending:
    def test_equal_weight_blend(self) -> None:
        a = PersonalityTraits(warmth=0.2, creativity=0.8)
        b = PersonalityTraits(warmth=0.8, creativity=0.2)
        result = blend_personality(a, b, weight_a=0.5, mutation_rate=0.0)
        assert abs(result.warmth - 0.5) < 0.01
        assert abs(result.creativity - 0.5) < 0.01

    def test_dominant_weight_blend(self) -> None:
        a = PersonalityTraits(warmth=1.0, creativity=0.0)
        b = PersonalityTraits(warmth=0.0, creativity=1.0)
        result = blend_personality(a, b, weight_a=0.8, mutation_rate=0.0)
        assert result.warmth > 0.7
        assert result.creativity < 0.3

    def test_mutation_changes_values(self) -> None:
        import random
        rng = random.Random(42)
        a = PersonalityTraits(warmth=0.5)
        b = PersonalityTraits(warmth=0.5)
        result = blend_personality(a, b, weight_a=0.5, mutation_rate=1.0, rng=rng)
        # With 100% mutation rate, at least some traits should differ from 0.5
        all_same = all(
            abs(getattr(result, t) - 0.5) < 0.001
            for t in ["warmth", "formality", "humor", "verbosity"]
        )
        assert not all_same, "Mutation should change at least some traits"

    def test_traits_clamped(self) -> None:
        import random
        rng = random.Random(99)
        a = PersonalityTraits(warmth=0.99)
        b = PersonalityTraits(warmth=0.99)
        result = blend_personality(a, b, weight_a=0.5, mutation_rate=1.0, rng=rng)
        assert 0.0 <= result.warmth <= 1.0

    def test_multi_parent_blend(self) -> None:
        parents = [
            PersonalityTraits(warmth=0.0),
            PersonalityTraits(warmth=0.5),
            PersonalityTraits(warmth=1.0),
        ]
        result = blend_personality_multi(parents, [0.33, 0.34, 0.33])
        assert abs(result.warmth - 0.5) < 0.05


class TestCapabilityMerging:
    def test_union_capabilities(self) -> None:
        a = Capabilities(primary=["closing", "negotiation"], secondary=["email"])
        b = Capabilities(primary=["copywriting", "social_media"], secondary=["seo"])
        result = merge_capabilities(a, b, dominant="parent_a")
        assert "closing" in result.primary
        assert "copywriting" in result.primary
        assert len(result.primary) == 4

    def test_overflow_to_secondary(self) -> None:
        a = Capabilities(primary=[f"skill_{i}" for i in range(8)])
        b = Capabilities(primary=[f"bskill_{i}" for i in range(5)])
        result = merge_capabilities(a, b, dominant="parent_a", max_primary=10)
        assert len(result.primary) == 10
        assert len(result.secondary) >= 3  # overflow

    def test_dominant_priority(self) -> None:
        a = Capabilities(primary=["a1", "a2"])
        b = Capabilities(primary=["b1", "b2"])
        result = merge_capabilities(a, b, dominant="parent_a")
        # Dominant parent's caps should come first
        assert result.primary[0] == "a1"


class TestToolMerging:
    def test_union_tools(self) -> None:
        a = [ToolConfig(id="crm"), ToolConfig(id="email")]
        b = [ToolConfig(id="social"), ToolConfig(id="email")]
        result = merge_tools(a, b)
        ids = [t.id for t in result]
        assert "crm" in ids
        assert "social" in ids
        assert "email" in ids
        assert len(result) == 3  # deduped

    def test_permission_union(self) -> None:
        a = [ToolConfig(id="email", permissions=["send"])]
        b = [ToolConfig(id="email", permissions=["read"])]
        result = merge_tools(a, b)
        email = [t for t in result if t.id == "email"][0]
        assert "send" in email.permissions
        assert "read" in email.permissions


class TestRuleMerging:
    def test_hard_rules_union(self) -> None:
        a = Rules(hard_rules=["Rule A", "Rule B"])
        b = Rules(hard_rules=["Rule B", "Rule C"])
        merged, conflicts = merge_rules(a, b)
        assert len(merged.hard_rules) == 3  # deduped
        assert "Rule A" in merged.hard_rules

    def test_guardrails_union(self) -> None:
        a = Rules(guardrails=["Safety 1"])
        b = Rules(guardrails=["Safety 2"])
        merged, _ = merge_rules(a, b)
        assert len(merged.guardrails) == 2


class TestLLMConfigMerging:
    def test_dominant_model(self) -> None:
        a = LLMConfig(primary_model="claude-sonnet-4-5-20250514", temperature=0.7)
        b = LLMConfig(primary_model="gpt-4o", temperature=0.9)
        result = merge_llm_config(a, b, dominant="parent_a")
        assert result.primary_model == "claude-sonnet-4-5-20250514"

    def test_temperature_averaging(self) -> None:
        a = LLMConfig(temperature=0.6)
        b = LLMConfig(temperature=1.0)
        result = merge_llm_config(a, b, dominant="parent_a", weight_a=0.5)
        assert abs(result.temperature - 0.8) < 0.01


# ─── Breeder Tests ────────────────────────────────────────────────────


class TestCrossoverBreeder:
    @pytest.mark.asyncio
    async def test_basic_crossover(self) -> None:
        breeder = CrossoverBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = CrossoverConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            dominance_weight=0.6,
            mutation_rate=0.0,
        )
        offspring, result = await breeder.breed(parent_a, parent_b, config)

        assert offspring.identity.agent_id != parent_a.identity.agent_id
        assert offspring.versioning.generation == 1
        assert result.method == "crossover"
        assert len(offspring.lineage.parents) == 2
        assert "sales-001" in offspring.lineage.parents
        assert "marketing-001" in offspring.lineage.parents

    @pytest.mark.asyncio
    async def test_crossover_inherits_capabilities(self) -> None:
        breeder = CrossoverBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = CrossoverConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            mutation_rate=0.0,
        )
        offspring, _ = await breeder.breed(parent_a, parent_b, config)

        # Should have capabilities from both parents
        all_caps = offspring.capabilities.primary + offspring.capabilities.secondary
        assert "closing" in all_caps or "closing" in offspring.capabilities.primary
        assert "copywriting" in all_caps or "copywriting" in offspring.capabilities.primary

    @pytest.mark.asyncio
    async def test_crossover_merges_tools(self) -> None:
        breeder = CrossoverBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = CrossoverConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            mutation_rate=0.0,
        )
        offspring, _ = await breeder.breed(parent_a, parent_b, config)

        tool_ids = [t.id for t in offspring.tools]
        assert "crm" in tool_ids
        assert "social_api" in tool_ids
        assert "email" in tool_ids  # Shared tool, deduped

    @pytest.mark.asyncio
    async def test_crossover_merges_knowledge(self) -> None:
        breeder = CrossoverBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = CrossoverConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            mutation_rate=0.0,
        )
        offspring, _ = await breeder.breed(parent_a, parent_b, config)

        kb_ids = [kb.id for kb in offspring.knowledge]
        assert "product_docs" in kb_ids
        assert "brand_guide" in kb_ids


class TestMutationBreeder:
    @pytest.mark.asyncio
    async def test_basic_mutation(self) -> None:
        breeder = MutationBreeder()
        parent = make_sales_agent()

        config = MutationConfig(
            parent_id="sales-001",
            mutation_rate=0.5,
            mutation_seed=42,
        )
        offspring, result = await breeder.breed(parent, config)

        assert offspring.identity.agent_id != parent.identity.agent_id
        assert offspring.versioning.generation == 1
        assert result.method == "mutation"
        assert len(result.mutations_applied) > 0

    @pytest.mark.asyncio
    async def test_mutation_is_reproducible(self) -> None:
        breeder = MutationBreeder()
        parent = make_sales_agent()

        config = MutationConfig(
            parent_id="sales-001",
            mutation_rate=0.5,
            mutation_seed=42,
        )
        offspring_1, result_1 = await breeder.breed(parent, config)
        offspring_2, result_2 = await breeder.breed(parent, config)

        # Same seed should produce same mutations
        assert len(result_1.mutations_applied) == len(result_2.mutations_applied)
        for m1, m2 in zip(result_1.mutations_applied, result_2.mutations_applied):
            assert m1.type == m2.type

    @pytest.mark.asyncio
    async def test_zero_mutation_rate(self) -> None:
        breeder = MutationBreeder()
        parent = make_sales_agent()

        config = MutationConfig(parent_id="sales-001", mutation_rate=0.0)
        offspring, result = await breeder.breed(parent, config)

        assert len(result.mutations_applied) == 0


class TestFusionBreeder:
    @pytest.mark.asyncio
    async def test_three_parent_fusion(self) -> None:
        breeder = FusionBreeder()
        parents = [make_sales_agent(), make_marketing_agent(), make_support_agent()]

        config = FusionConfig(
            parent_ids=["sales-001", "marketing-001", "support-001"],
            weights=[0.4, 0.35, 0.25],
            mutation_rate=0.0,
        )
        offspring, result = await breeder.breed(parents, config)

        assert offspring.versioning.generation == 1
        assert result.method == "fusion"
        assert len(result.parent_ids) == 3

        # Should have capabilities from all three parents
        all_caps = (
            offspring.capabilities.primary
            + offspring.capabilities.secondary
            + offspring.capabilities.developing
        )
        assert len(all_caps) > 5  # Combined from 3 parents


class TestDirectedBreeder:
    @pytest.mark.asyncio
    async def test_directed_breeding(self) -> None:
        breeder = DirectedBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = DirectedConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            trait_map={
                "personality": "parent_a",
                "capabilities": "parent_b",
                "tools": "union",
                "rules": "parent_a",
                "llm": "parent_b",
            },
        )
        offspring, result = await breeder.breed(parent_a, parent_b, config)

        assert result.method == "directed"

        # Personality from parent_a
        assert abs(offspring.personality.warmth - parent_a.personality.warmth) < 0.01

        # Capabilities from parent_b
        assert "copywriting" in offspring.capabilities.primary

        # LLM from parent_b
        assert offspring.llm.primary_model == parent_b.llm.primary_model

    @pytest.mark.asyncio
    async def test_directed_trait_override(self) -> None:
        breeder = DirectedBreeder()
        parent_a = make_sales_agent()
        parent_b = make_marketing_agent()

        config = DirectedConfig(
            parent_a_id="sales-001",
            parent_b_id="marketing-001",
            trait_map={
                "personality": "parent_a",
                "personality.creativity": "parent_b",  # Override just creativity
                "capabilities": "union",
                "tools": "union",
                "rules": "union",
                "llm": "parent_a",
            },
        )
        offspring, _ = await breeder.breed(parent_a, parent_b, config)

        # Most traits from parent_a, but creativity from parent_b
        assert abs(offspring.personality.warmth - parent_a.personality.warmth) < 0.01
        assert abs(offspring.personality.creativity - parent_b.personality.creativity) < 0.01
