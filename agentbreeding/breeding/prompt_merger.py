"""Prompt Merger — combines system prompts from parent agents.

Two modes:
1. Template-based (deterministic, fast, free) — default
2. LLM-assisted (creative, non-deterministic, costs tokens) — opt-in
"""

from __future__ import annotations

from agentbreeding.core.llm_gateway import LLMGateway, get_llm_gateway


def merge_prompts_template(
    prompt_a: str,
    prompt_b: str,
    name_a: str,
    name_b: str,
    offspring_name: str,
    offspring_description: str = "",
    weight_a: float = 0.6,
) -> str:
    """Merge two system prompts using a deterministic template approach.

    This is the default merger — fast, free, and reproducible.
    It structures the merged prompt with clear sections from each parent.

    Args:
        prompt_a: System prompt of parent A.
        prompt_b: System prompt of parent B.
        name_a: Name of parent A.
        name_b: Name of parent B.
        offspring_name: Name of the offspring agent.
        offspring_description: Description of what the offspring does.
        weight_a: How much parent A's prompt dominates (for ordering/emphasis).

    Returns:
        Merged system prompt string.
    """
    # Determine primary and secondary based on weight
    if weight_a >= 0.5:
        primary_prompt, primary_name = prompt_a, name_a
        secondary_prompt, secondary_name = prompt_b, name_b
    else:
        primary_prompt, primary_name = prompt_b, name_b
        secondary_prompt, secondary_name = prompt_a, name_a

    merged = f"""You are {{name}}, a hybrid AI agent bred from {primary_name} and {secondary_name}.

YOUR ROLE:
{{description}}

YOUR PERSONALITY:
{{personality_description}}

YOUR CORE CAPABILITIES:
{{capabilities}}

YOUR RULES:
{{rules_as_bullet_list}}

PRIMARY EXPERTISE (from {primary_name}):
{_extract_methodology(primary_prompt)}

SECONDARY EXPERTISE (from {secondary_name}):
{_extract_methodology(secondary_prompt)}

KNOWLEDGE:
You have access to: {{knowledge_base_names}}

When responding, blend your expertise from both domains. Use your primary expertise as
your default approach, and augment with your secondary expertise when relevant."""

    # Enforce token limit (~4000 tokens ≈ ~16000 chars)
    if len(merged) > 16000:
        merged = merged[:16000] + "\n\n[Prompt truncated to fit token limit]"

    return merged


async def merge_prompts_llm(
    prompt_a: str,
    prompt_b: str,
    name_a: str,
    name_b: str,
    offspring_name: str,
    weight_a: float = 0.6,
    gateway: LLMGateway | None = None,
) -> str:
    """Merge two system prompts using an LLM for creative combination.

    This produces higher-quality merges but costs tokens and is non-deterministic.

    Args:
        prompt_a: System prompt of parent A.
        prompt_b: System prompt of parent B.
        name_a: Name of parent A.
        name_b: Name of parent B.
        offspring_name: Name of the offspring agent.
        weight_a: How much parent A's prompt should be weighted.
        gateway: LLM gateway to use.

    Returns:
        LLM-generated merged system prompt.
    """
    gw = gateway or get_llm_gateway()

    merge_instruction = f"""You are a prompt engineer. Combine these two AI agent system prompts into ONE coherent system prompt for a hybrid agent named "{offspring_name}".

PARENT A ("{name_a}") — weight this {weight_a:.0%}:
---
{prompt_a[:3000]}
---

PARENT B ("{name_b}") — weight this {1-weight_a:.0%}:
---
{prompt_b[:3000]}
---

REQUIREMENTS:
- The merged prompt must incorporate capabilities from BOTH parents
- Parent A's expertise should be weighted {weight_a:.0%} (more prominent)
- Keep the merged prompt under 2000 words
- Use template variables: {{name}}, {{description}}, {{personality_description}}, {{capabilities}}, {{rules_as_bullet_list}}, {{knowledge_base_names}}
- Make it sound like ONE cohesive agent, not two agents stitched together
- Preserve any domain-specific methodologies (e.g., SPIN selling, AIDA framework)

Output ONLY the merged system prompt, nothing else."""

    response = await gw.complete(
        messages=[{"role": "user", "content": merge_instruction}],
        temperature=0.4,  # Low temperature for consistency
        max_tokens=3000,
        task_type="content_creation",
    )

    merged = response.content.strip()

    # Enforce token limit
    if len(merged) > 16000:
        merged = merged[:16000]

    return merged


# ─── Helpers ──────────────────────────────────────────────────────────


def _extract_methodology(prompt: str) -> str:
    """Extract the methodology/expertise section from a system prompt.

    Looks for sections with headers like METHODOLOGY, PRINCIPLES, EXPERTISE,
    and extracts the content. Falls back to first meaningful paragraph.
    """
    lines = prompt.strip().split("\n")
    methodology_lines: list[str] = []
    capturing = False

    # Keywords that start methodology sections
    section_keywords = [
        "methodology", "principles", "approach", "technique",
        "framework", "strategy", "expertise", "how to",
    ]

    # Keywords that end methodology sections (start of a new section)
    end_keywords = [
        "knowledge", "rules", "your role", "your personality",
        "capabilities", "escalation", "your core",
    ]

    for line in lines:
        line_lower = line.strip().lower()

        if any(kw in line_lower for kw in end_keywords) and capturing:
            break

        if any(kw in line_lower for kw in section_keywords):
            capturing = True
            continue

        if capturing and line.strip():
            methodology_lines.append(line)

    if methodology_lines:
        return "\n".join(methodology_lines[:15])  # Cap at 15 lines

    # Fallback: extract bullet points from the prompt
    bullets = [l for l in lines if l.strip().startswith("- ")]
    if bullets:
        return "\n".join(bullets[:10])

    return "(Inherited general expertise)"
