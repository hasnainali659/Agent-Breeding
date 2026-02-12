"""Tests for Agent Genome models and YAML loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentbreeding.models.genome import (
    AgentDomain,
    AgentGenome,
    Budget,
    Capabilities,
    EvaluationConfig,
    EvalMetric,
    Identity,
    LLMConfig,
    PersonalityTraits,
    Rules,
    ToolConfig,
    Versioning,
)
from agentbreeding.utils.yaml_loader import (
    GenomeLoadError,
    genome_to_dict,
    genome_to_yaml,
    load_genome_yaml,
    parse_genome_dict,
    parse_genome_string,
)


# ─── Genome Model Tests ───────────────────────────────────────────────


class TestIdentity:
    def test_minimal_identity(self) -> None:
        identity = Identity(agent_id="test-001", name="Test Agent")
        assert identity.agent_id == "test-001"
        assert identity.name == "Test Agent"
        assert identity.avatar == "🤖"
        assert identity.domain == AgentDomain.CUSTOM

    def test_full_identity(self) -> None:
        identity = Identity(
            agent_id="sales-001",
            name="Sales Bot",
            avatar="💰",
            description="A sales agent",
            domain=AgentDomain.SALES,
            tags=["b2c", "ecommerce"],
        )
        assert identity.domain == AgentDomain.SALES
        assert len(identity.tags) == 2


class TestPersonalityTraits:
    def test_default_traits(self) -> None:
        traits = PersonalityTraits()
        assert traits.warmth == 0.5
        assert traits.creativity == 0.5

    def test_custom_traits(self) -> None:
        traits = PersonalityTraits(
            warmth=0.9,
            custom_traits={"technical_depth": 0.8},
        )
        assert traits.warmth == 0.9
        assert traits.custom_traits["technical_depth"] == 0.8

    def test_trait_clamping(self) -> None:
        """Traits must be between 0.0 and 1.0."""
        with pytest.raises(ValidationError):
            PersonalityTraits(warmth=1.5)
        with pytest.raises(ValidationError):
            PersonalityTraits(warmth=-0.1)

    def test_custom_trait_validation(self) -> None:
        with pytest.raises(ValidationError):
            PersonalityTraits(custom_traits={"bad": 2.0})

    def test_trait_names(self) -> None:
        traits = PersonalityTraits(custom_traits={"extra": 0.5})
        names = traits.trait_names()
        assert "warmth" in names
        assert "extra" in names
        assert len(names) == 13  # 12 built-in + 1 custom

    def test_get_set_trait(self) -> None:
        traits = PersonalityTraits(warmth=0.3)
        assert traits.get_trait("warmth") == 0.3

        traits.set_trait("warmth", 0.8)
        assert traits.warmth == 0.8

        # Clamping
        traits.set_trait("warmth", 1.5)
        assert traits.warmth == 1.0

        traits.set_trait("warmth", -0.5)
        assert traits.warmth == 0.0

    def test_to_description(self) -> None:
        traits = PersonalityTraits(warmth=0.9, creativity=0.1, humor=0.5)
        desc = traits.to_description()
        assert "warm" in desc.lower() or "friendly" in desc.lower()
        assert isinstance(desc, str)
        assert len(desc) > 50


class TestCapabilities:
    def test_primary_limit(self) -> None:
        """Max 10 primary capabilities."""
        with pytest.raises(ValidationError):
            Capabilities(primary=["skill"] * 11)

    def test_valid_capabilities(self) -> None:
        caps = Capabilities(
            primary=["closing", "negotiation"],
            secondary=["data_analysis"],
            developing=["coding"],
        )
        assert len(caps.primary) == 2


class TestToolConfig:
    def test_tool_limit_on_genome(self) -> None:
        """Max 12 tools per agent."""
        tools = [ToolConfig(id=f"tool_{i}") for i in range(13)]
        with pytest.raises(ValidationError):
            AgentGenome(
                identity=Identity(agent_id="test", name="Test"),
                tools=tools,
            )


class TestEvaluationConfig:
    def test_metric_weights_must_sum_to_one(self) -> None:
        with pytest.raises(ValidationError):
            EvaluationConfig(metrics=[
                EvalMetric(name="quality", weight=0.5, target=8.0),
                EvalMetric(name="accuracy", weight=0.3, target=0.9),
                # Missing 0.2 — sums to 0.8
            ])

    def test_valid_metrics(self) -> None:
        config = EvaluationConfig(metrics=[
            EvalMetric(name="quality", weight=0.6, target=8.0),
            EvalMetric(name="accuracy", weight=0.4, target=0.9),
        ])
        assert len(config.metrics) == 2


class TestAgentGenome:
    def test_minimal_genome(self) -> None:
        genome = AgentGenome(
            identity=Identity(agent_id="test-001", name="Test Agent"),
        )
        assert genome.identity.name == "Test Agent"
        assert genome.versioning.generation == 0
        assert genome.llm.primary_model == "claude-sonnet-4-5-20250514"
        assert genome.status.value == "draft"

    def test_build_system_prompt(self) -> None:
        genome = AgentGenome(
            identity=Identity(
                agent_id="test",
                name="TestBot",
                description="A helpful test bot",
            ),
            system_prompt="You are {name}. {description}",
            rules=Rules(hard_rules=["Be honest"]),
        )
        prompt = genome.build_system_prompt()
        assert "TestBot" in prompt
        assert "A helpful test bot" in prompt

    def test_genome_hash_deterministic(self) -> None:
        genome = AgentGenome(
            identity=Identity(agent_id="test", name="Test"),
            personality=PersonalityTraits(warmth=0.8),
        )
        hash1 = genome.genome_hash()
        hash2 = genome.genome_hash()
        assert hash1 == hash2
        assert len(hash1) == 16

    def test_genome_hash_different_for_different_genomes(self) -> None:
        genome_a = AgentGenome(
            identity=Identity(agent_id="a", name="Agent A"),
            personality=PersonalityTraits(warmth=0.2),
        )
        genome_b = AgentGenome(
            identity=Identity(agent_id="b", name="Agent B"),
            personality=PersonalityTraits(warmth=0.9),
        )
        assert genome_a.genome_hash() != genome_b.genome_hash()

    def test_system_prompt_too_long(self) -> None:
        with pytest.raises(ValidationError):
            AgentGenome(
                identity=Identity(agent_id="test", name="Test"),
                system_prompt="x" * 20000,
            )


# ─── YAML Loader Tests ────────────────────────────────────────────────


class TestYAMLLoader:
    def test_parse_minimal_yaml(self) -> None:
        yaml_str = """
identity:
  name: "YAML Test Agent"
  domain: "sales"
"""
        genome = parse_genome_string(yaml_str)
        assert genome.identity.name == "YAML Test Agent"
        assert genome.identity.agent_id  # Auto-generated

    def test_parse_full_yaml(self) -> None:
        yaml_str = """
identity:
  agent_id: "yaml-full-001"
  name: "Full YAML Agent"
  avatar: "🧪"
  description: "A fully specified agent"
  domain: "marketing"
  tags: ["test", "yaml"]

llm:
  primary_model: "gpt-4o"
  temperature: 0.8

personality:
  warmth: 0.9
  creativity: 0.85

capabilities:
  primary:
    - "copywriting"
    - "social_media"

rules:
  hard_rules:
    - "Always be truthful"
  soft_rules:
    - "Keep it brief"
"""
        genome = parse_genome_string(yaml_str)
        assert genome.identity.agent_id == "yaml-full-001"
        assert genome.personality.warmth == 0.9
        assert len(genome.capabilities.primary) == 2
        assert len(genome.rules.hard_rules) == 1

    def test_parse_missing_identity_fails(self) -> None:
        yaml_str = """
llm:
  primary_model: "gpt-4o"
"""
        with pytest.raises(GenomeLoadError, match="missing required 'identity'"):
            parse_genome_string(yaml_str)

    def test_parse_invalid_yaml(self) -> None:
        with pytest.raises(GenomeLoadError, match="Invalid YAML"):
            parse_genome_string("{{invalid: yaml: [")

    def test_parse_dict(self) -> None:
        data = {
            "identity": {"name": "Dict Agent", "domain": "support"},
            "personality": {"warmth": 0.7},
        }
        genome = parse_genome_dict(data)
        assert genome.identity.name == "Dict Agent"
        assert genome.personality.warmth == 0.7

    def test_load_template_file(self) -> None:
        template_path = Path(__file__).parent.parent / "templates" / "sales" / "closer.yaml"
        if template_path.exists():
            genome = load_genome_yaml(template_path)
            assert genome.identity.name == "Sales Closer"
            assert genome.identity.domain == AgentDomain.SALES
            assert len(genome.capabilities.primary) > 0

    def test_genome_to_yaml_roundtrip(self) -> None:
        original = AgentGenome(
            identity=Identity(agent_id="round-trip", name="Roundtrip Agent"),
            personality=PersonalityTraits(warmth=0.8, creativity=0.3),
        )
        yaml_str = genome_to_yaml(original)
        restored = parse_genome_string(yaml_str)
        assert restored.identity.name == original.identity.name
        assert restored.personality.warmth == original.personality.warmth
        assert restored.personality.creativity == original.personality.creativity

    def test_genome_to_dict(self) -> None:
        genome = AgentGenome(
            identity=Identity(agent_id="dict-test", name="Dict Test"),
        )
        data = genome_to_dict(genome)
        assert isinstance(data, dict)
        assert data["identity"]["name"] == "Dict Test"

    def test_file_not_found(self) -> None:
        with pytest.raises(GenomeLoadError, match="not found"):
            load_genome_yaml("/nonexistent/path.yaml")

    def test_wrong_extension(self) -> None:
        with pytest.raises(GenomeLoadError, match="Expected .yaml"):
            load_genome_yaml("somefile.json")


# ─── Validator Tests ───────────────────────────────────────────────────


class TestValidators:
    def test_breeding_compatibility_basic(self) -> None:
        from agentbreeding.utils.validators import check_breeding_compatibility

        parent_a = AgentGenome(
            identity=Identity(agent_id="parent-a", name="A", domain=AgentDomain.SALES),
            personality=PersonalityTraits(warmth=0.3, creativity=0.2, assertiveness=0.8),
            capabilities=Capabilities(primary=["closing", "negotiation", "lead_qualification"]),
        )
        parent_b = AgentGenome(
            identity=Identity(agent_id="parent-b", name="B", domain=AgentDomain.MARKETING),
            personality=PersonalityTraits(warmth=0.9, creativity=0.9, assertiveness=0.3),
            capabilities=Capabilities(primary=["copywriting", "social_media", "branding"]),
        )

        result = check_breeding_compatibility(parent_a, parent_b)
        assert result.compatible is True

    def test_cannot_breed_with_self(self) -> None:
        from agentbreeding.utils.validators import check_breeding_compatibility

        agent = AgentGenome(
            identity=Identity(agent_id="same", name="Same"),
        )
        result = check_breeding_compatibility(agent, agent)
        assert result.compatible is False
        assert any("itself" in r for r in result.reasons)

    def test_not_breedable(self) -> None:
        from agentbreeding.models.genome import BreedingPreferences
        from agentbreeding.utils.validators import check_breeding_compatibility

        parent_a = AgentGenome(
            identity=Identity(agent_id="a", name="A"),
            breeding=BreedingPreferences(breedable=False),
        )
        parent_b = AgentGenome(
            identity=Identity(agent_id="b", name="B"),
        )
        result = check_breeding_compatibility(parent_a, parent_b)
        assert result.compatible is False

    def test_genome_similarity(self) -> None:
        from agentbreeding.utils.validators import calculate_genome_similarity

        genome_a = AgentGenome(
            identity=Identity(agent_id="a", name="A", domain=AgentDomain.SALES),
            personality=PersonalityTraits(warmth=0.5),
        )
        genome_b = AgentGenome(
            identity=Identity(agent_id="b", name="B", domain=AgentDomain.SALES),
            personality=PersonalityTraits(warmth=0.5),
        )
        # Identical traits + same domain → high similarity
        sim = calculate_genome_similarity(genome_a, genome_b)
        assert sim > 0.7

        # Very different
        genome_c = AgentGenome(
            identity=Identity(agent_id="c", name="C", domain=AgentDomain.DEV),
            personality=PersonalityTraits(
                warmth=0.1, creativity=0.9, assertiveness=0.1
            ),
            capabilities=Capabilities(primary=["coding", "testing"]),
        )
        sim2 = calculate_genome_similarity(genome_a, genome_c)
        assert sim2 < sim  # Should be less similar
