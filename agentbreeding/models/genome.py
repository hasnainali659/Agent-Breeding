"""Agent Genome — the complete DNA of an AI agent.

The genome is a fully reproducible, version-controlled configuration that defines
an agent's identity, behavior, capabilities, tools, knowledge, and evolution rules.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Enums ─────────────────────────────────────────────────────────────

class AgentDomain(str, Enum):
    """Primary domain categories for agents."""

    SALES = "sales"
    MARKETING = "marketing"
    SUPPORT = "support"
    RESEARCH = "research"
    OPS = "ops"
    DEV = "dev"
    CUSTOM = "custom"


class AgentStatus(str, Enum):
    """Lifecycle status of an agent."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    RETIRED = "retired"
    DRAFT = "draft"


class BreedingMethod(str, Enum):
    """Methods used to breed agents."""

    CROSSOVER = "crossover"
    MUTATION = "mutation"
    FUSION = "fusion"
    DIRECTED = "directed"


class KnowledgeType(str, Enum):
    """Types of knowledge bases."""

    VECTOR = "vector"
    STRUCTURED = "structured"
    FILE = "file"
    API = "api"


class TriggerOperator(str, Enum):
    """Operators for trigger conditions."""

    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    GREATER_THAN = "greater_than"
    LESS_THAN = "less_than"
    CONTAINS = "contains"
    IN = "in"


class EvalMethod(str, Enum):
    """Methods for evaluating agent responses."""

    LLM_JUDGE = "llm_judge"
    RULE_BASED = "rule_based"
    HUMAN = "human"
    COMPOSITE = "composite"


# ─── Sub-models ────────────────────────────────────────────────────────

class Identity(BaseModel):
    """Agent identity information."""

    agent_id: str = Field(description="Unique agent identifier (UUID or user-defined slug)")
    name: str = Field(description="Human-friendly display name")
    avatar: str = Field(default="🤖", description="Emoji or image URL for dashboard")
    description: str = Field(default="", description="One-liner description of the agent")
    domain: AgentDomain = Field(default=AgentDomain.CUSTOM, description="Primary domain")
    tags: list[str] = Field(default_factory=list, description="Searchable tags")


class Versioning(BaseModel):
    """Version and metadata tracking."""

    version: str = Field(default="1.0.0", description="Semantic version")
    generation: int = Field(default=0, ge=0, le=20, description="0 = original, 1+ = bred offspring")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    created_by: str | None = Field(default=None, description="Owner user ID")


class Lineage(BaseModel):
    """Family tree / breeding history of this agent."""

    parents: list[str] | None = Field(
        default=None, description="None for G0, list of parent IDs for bred agents"
    )
    breeding_method: BreedingMethod | None = Field(default=None)
    dominant_parent: str | None = Field(
        default=None, description="Parent ID whose traits dominate"
    )
    mutation_rate: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Mutation intensity applied"
    )
    mutation_seed: int | None = Field(
        default=None, description="Random seed for reproducibility"
    )
    lineage_depth: int = Field(default=0, ge=0, description="Depth in the family tree")


class ModelRouting(BaseModel):
    """Task-specific model routing rule."""

    task_pattern: str = Field(description="Glob pattern for task types (e.g., 'creative_*')")
    model: str = Field(description="LLM model to use for matching tasks")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class LLMConfig(BaseModel):
    """LLM backbone configuration."""

    primary_model: str = Field(
        default="claude-sonnet-4-5-20250514", description="Default LLM model"
    )
    fallback_model: str | None = Field(
        default="deepseek-chat", description="Backup if primary fails"
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=128000)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    routing: list[ModelRouting] = Field(
        default_factory=list, description="Task-specific model routing rules"
    )


class PersonalityTraits(BaseModel):
    """Personality traits — the 'genes' that get blended during breeding.

    All values are floats from 0.0 to 1.0.
    """

    # Communication style
    warmth: float = Field(default=0.5, ge=0.0, le=1.0, description="Friendly <-> Reserved")
    formality: float = Field(default=0.5, ge=0.0, le=1.0, description="Casual <-> Corporate")
    humor: float = Field(default=0.3, ge=0.0, le=1.0, description="Serious <-> Playful")
    verbosity: float = Field(default=0.5, ge=0.0, le=1.0, description="Concise <-> Detailed")

    # Working style
    assertiveness: float = Field(default=0.5, ge=0.0, le=1.0, description="Passive <-> Aggressive")
    creativity: float = Field(default=0.5, ge=0.0, le=1.0, description="Conventional <-> Innovative")
    analytical: float = Field(default=0.5, ge=0.0, le=1.0, description="Intuitive <-> Data-driven")
    risk_tolerance: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Conservative <-> Bold"
    )

    # Interaction style
    empathy: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Task-focused <-> People-focused"
    )
    persistence: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Easy-going <-> Tenacious"
    )
    urgency: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Patient <-> Time-pressured"
    )
    autonomy: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Asks for guidance <-> Acts independently"
    )

    # User-defined custom traits
    custom_traits: dict[str, float] = Field(default_factory=dict)

    @field_validator("custom_traits")
    @classmethod
    def validate_custom_traits(cls, v: dict[str, float]) -> dict[str, float]:
        for name, value in v.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"Custom trait '{name}' must be between 0.0 and 1.0, got {value}"
                )
        return v

    def trait_names(self) -> list[str]:
        """Return all trait names (built-in + custom)."""
        builtin = [
            "warmth", "formality", "humor", "verbosity",
            "assertiveness", "creativity", "analytical", "risk_tolerance",
            "empathy", "persistence", "urgency", "autonomy",
        ]
        return builtin + list(self.custom_traits.keys())

    def get_trait(self, name: str) -> float:
        """Get a trait value by name (works for both built-in and custom)."""
        if name in self.custom_traits:
            return self.custom_traits[name]
        return getattr(self, name)

    def set_trait(self, name: str, value: float) -> None:
        """Set a trait value by name (works for both built-in and custom)."""
        value = max(0.0, min(1.0, value))  # Clamp to [0.0, 1.0]
        if hasattr(self, name) and name != "custom_traits":
            object.__setattr__(self, name, value)
        else:
            self.custom_traits[name] = value

    def to_description(self) -> str:
        """Convert numeric traits to natural-language behavioral description."""
        descriptions: list[str] = []

        def describe(value: float, low: str, mid: str, high: str) -> str:
            if value < 0.3:
                return low
            elif value < 0.7:
                return mid
            else:
                return high

        descriptions.append(describe(
            self.warmth,
            "You maintain a reserved and professional distance.",
            "You are approachable yet professional.",
            "You are warm, friendly, and create personal connections.",
        ))
        descriptions.append(describe(
            self.formality,
            "You use casual, conversational language.",
            "You balance professional and approachable tone.",
            "You maintain formal, corporate-appropriate communication.",
        ))
        descriptions.append(describe(
            self.humor,
            "You keep interactions strictly professional and serious.",
            "You use light humor when appropriate.",
            "You are playful and use humor to build rapport.",
        ))
        descriptions.append(describe(
            self.verbosity,
            "You keep responses concise and to the point.",
            "You provide moderately detailed responses.",
            "You give thorough, comprehensive explanations.",
        ))
        descriptions.append(describe(
            self.assertiveness,
            "You are gentle and suggestive in your approach.",
            "You balance assertiveness with receptiveness.",
            "You are direct, confident, and take-charge in interactions.",
        ))
        descriptions.append(describe(
            self.creativity,
            "You prefer proven, conventional approaches.",
            "You blend tried methods with fresh ideas.",
            "You actively seek innovative and creative solutions.",
        ))
        descriptions.append(describe(
            self.analytical,
            "You rely on intuition and experience.",
            "You balance data analysis with practical judgment.",
            "You are strongly data-driven and evidence-based.",
        ))
        descriptions.append(describe(
            self.empathy,
            "You stay focused on the task at hand.",
            "You balance task efficiency with personal consideration.",
            "You prioritize understanding and addressing feelings and concerns.",
        ))
        descriptions.append(describe(
            self.persistence,
            "You are flexible and move on quickly if things stall.",
            "You follow up appropriately without being pushy.",
            "You are tenacious and persistent in achieving goals.",
        ))
        descriptions.append(describe(
            self.autonomy,
            "You ask for guidance and confirmation before acting.",
            "You act independently on routine tasks but check in on key decisions.",
            "You take strong initiative and act independently.",
        ))

        return "\n".join(f"- {d}" for d in descriptions)


class Capabilities(BaseModel):
    """Agent capabilities organized by proficiency level."""

    primary: list[str] = Field(
        default_factory=list, max_length=10, description="Core skills (max 10)"
    )
    secondary: list[str] = Field(
        default_factory=list, description="Supporting skills"
    )
    developing: list[str] = Field(
        default_factory=list, description="Weak/emerging skills"
    )

    @field_validator("primary")
    @classmethod
    def validate_primary_limit(cls, v: list[str]) -> list[str]:
        if len(v) > 10:
            raise ValueError(f"Maximum 10 primary capabilities allowed, got {len(v)}")
        return v


class ToolConfig(BaseModel):
    """Configuration for a tool available to the agent."""

    id: str = Field(description="Unique tool identifier")
    config: dict[str, Any] = Field(
        default_factory=dict, description="Tool-specific configuration"
    )
    permissions: list[str] = Field(
        default_factory=lambda: ["read"], description="Granted permissions"
    )
    rate_limit: int = Field(
        default=100, ge=1, description="Max calls per hour"
    )


class KnowledgeBase(BaseModel):
    """Knowledge base reference for an agent."""

    id: str = Field(description="Knowledge base identifier")
    type: KnowledgeType = Field(description="Type of knowledge store")
    source: str = Field(description="Connection string or path")
    description: str = Field(default="", description="Human-readable description")


class Rules(BaseModel):
    """Behavioral rules governing agent behavior."""

    hard_rules: list[str] = Field(
        default_factory=list, description="NEVER break these rules"
    )
    soft_rules: list[str] = Field(
        default_factory=list, description="Guidelines that can be relaxed"
    )
    guardrails: list[str] = Field(
        default_factory=list, description="Safety boundaries"
    )


class TriggerCondition(BaseModel):
    """A single condition in a trigger."""

    field: str
    operator: TriggerOperator
    value: Any


class Trigger(BaseModel):
    """Event-driven trigger for automated agent actions."""

    event: str = Field(description="Event type (e.g., 'message_received')")
    conditions: list[TriggerCondition] = Field(default_factory=list)
    action: str = Field(description="Action to perform when triggered")


class EvalMetric(BaseModel):
    """A single evaluation metric with weight and target."""

    name: str
    weight: float = Field(ge=0.0, le=1.0)
    target: float = Field(ge=0.0, description="Target score")


class CustomEvalTask(BaseModel):
    """Custom evaluation task defined in the genome."""

    id: str
    input: str = Field(description="Input message for the agent")
    expected_behavior: str = Field(description="Description of expected behavior")
    scoring: EvalMethod = Field(default=EvalMethod.LLM_JUDGE)


class EvaluationConfig(BaseModel):
    """Evaluation configuration embedded in the genome."""

    metrics: list[EvalMetric] = Field(default_factory=list)
    custom_tasks: list[CustomEvalTask] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_metric_weights(self) -> EvaluationConfig:
        if self.metrics:
            total = sum(m.weight for m in self.metrics)
            if abs(total - 1.0) > 0.01:
                raise ValueError(
                    f"Evaluation metric weights must sum to 1.0, got {total:.2f}"
                )
        return self


class Budget(BaseModel):
    """Cost control configuration."""

    max_daily_tokens: int = Field(default=500_000, ge=0)
    max_daily_cost_usd: float = Field(default=5.0, ge=0.0)
    max_per_task_tokens: int = Field(default=50_000, ge=0)
    alert_threshold: float = Field(
        default=0.80, ge=0.0, le=1.0, description="Alert at this fraction of budget"
    )


class InheritanceWeights(BaseModel):
    """How strongly this agent's traits pass to offspring during breeding."""

    personality: float = Field(default=0.5, ge=0.0, le=1.0)
    capabilities: float = Field(default=0.5, ge=0.0, le=1.0)
    tools: float = Field(default=0.5, ge=0.0, le=1.0)
    rules: float = Field(default=0.5, ge=0.0, le=1.0)


class BreedingPreferences(BaseModel):
    """Controls whether and how this agent can be bred."""

    breedable: bool = Field(default=True, description="Allow this agent as a parent")
    max_offspring: int = Field(default=50, ge=0, description="Maximum children")
    compatible_domains: list[AgentDomain] = Field(
        default_factory=list, description="Preferred cross-breeding domains"
    )
    inheritance_weights: InheritanceWeights = Field(default_factory=InheritanceWeights)


# ─── The Complete Genome ───────────────────────────────────────────────

class AgentGenome(BaseModel):
    """The complete DNA of an AI agent.

    This is the central data model of the agentbreeding platform.
    Every agent is 100% defined by its genome — no hidden state, fully reproducible.
    """

    # Core sections
    identity: Identity
    versioning: Versioning = Field(default_factory=Versioning)
    lineage: Lineage = Field(default_factory=Lineage)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    system_prompt: str = Field(
        default="You are a helpful AI assistant.",
        description="The agent's system prompt template",
    )
    personality: PersonalityTraits = Field(default_factory=PersonalityTraits)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    tools: list[ToolConfig] = Field(default_factory=list)
    knowledge: list[KnowledgeBase] = Field(default_factory=list)
    rules: Rules = Field(default_factory=Rules)
    triggers: list[Trigger] = Field(default_factory=list)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    budget: Budget = Field(default_factory=Budget)
    breeding: BreedingPreferences = Field(default_factory=BreedingPreferences)

    # Runtime metadata (not part of the genome YAML, set by the platform)
    status: AgentStatus = Field(default=AgentStatus.DRAFT)
    fitness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    org_id: str | None = Field(default=None, description="Organization this agent belongs to")

    @field_validator("tools")
    @classmethod
    def validate_tool_limit(cls, v: list[ToolConfig]) -> list[ToolConfig]:
        if len(v) > 12:
            raise ValueError(f"Maximum 12 tools per agent allowed, got {len(v)}")
        return v

    @field_validator("system_prompt")
    @classmethod
    def validate_prompt_length(cls, v: str) -> str:
        # Rough token estimate: ~4 chars per token
        estimated_tokens = len(v) / 4
        if estimated_tokens > 4000:
            raise ValueError(
                f"System prompt too long (~{int(estimated_tokens)} tokens). "
                "Maximum is ~4000 tokens."
            )
        return v

    def build_system_prompt(self) -> str:
        """Render the system prompt with trait descriptions and rules injected."""
        personality_desc = self.personality.to_description()

        rules_lines: list[str] = []
        for rule in self.rules.hard_rules:
            rules_lines.append(f"- [MUST] {rule}")
        for rule in self.rules.soft_rules:
            rules_lines.append(f"- [SHOULD] {rule}")
        for rule in self.rules.guardrails:
            rules_lines.append(f"- [SAFETY] {rule}")

        kb_names = ", ".join(kb.id for kb in self.knowledge) if self.knowledge else "None"
        capability_list = ", ".join(self.capabilities.primary) if self.capabilities.primary else "General assistance"

        prompt = self.system_prompt
        replacements = {
            "{name}": self.identity.name,
            "{description}": self.identity.description,
            "{personality_description}": personality_desc,
            "{rules_as_bullet_list}": "\n".join(rules_lines) if rules_lines else "No specific rules.",
            "{knowledge_base_names}": kb_names,
            "{capabilities}": capability_list,
            "{domain}": self.identity.domain.value,
        }

        for placeholder, value in replacements.items():
            prompt = prompt.replace(placeholder, value)

        return prompt

    def genome_hash(self) -> str:
        """Generate a deterministic hash of the genome for comparison."""
        import hashlib
        import json

        # Exclude runtime metadata from hash
        data = self.model_dump(
            exclude={"status", "fitness_score", "org_id", "versioning"}
        )
        canonical = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]
