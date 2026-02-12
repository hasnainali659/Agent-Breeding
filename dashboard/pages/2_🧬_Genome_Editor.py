"""Genome Editor — visual YAML editor with live validation."""

import streamlit as st
import yaml

st.set_page_config(page_title="Genome Editor | agentbreeding", page_icon="🧬", layout="wide")
st.title("🧬 Genome Editor")
st.caption("Edit agent genomes with live validation")

DEFAULT_GENOME = """identity:
  name: "My Custom Agent"
  avatar: "🤖"
  description: "A custom AI agent"
  domain: "custom"
  tags: []

llm:
  primary_model: "claude-sonnet-4-5-20250514"
  temperature: 0.7

personality:
  warmth: 0.5
  formality: 0.5
  humor: 0.3
  creativity: 0.5
  assertiveness: 0.5
  empathy: 0.5

system_prompt: |
  You are {name}. {description}
  YOUR PERSONALITY:
  {personality_description}
  YOUR RULES:
  {rules_as_bullet_list}

capabilities:
  primary: []
  secondary: []

rules:
  hard_rules: []
  soft_rules: []

breeding:
  breedable: true
"""

col_editor, col_preview = st.columns([3, 2])

with col_editor:
    yaml_text = st.text_area("Genome YAML", value=DEFAULT_GENOME, height=500)

with col_preview:
    st.markdown("### Validation")
    try:
        data = yaml.safe_load(yaml_text)
        if not isinstance(data, dict):
            st.error("YAML must be a mapping")
        elif "identity" not in data:
            st.warning("Missing 'identity' section")
        else:
            identity = data.get("identity", {})
            st.success("Valid YAML")
            st.markdown(f"**Name:** {identity.get('name', '—')}")
            st.markdown(f"**Domain:** {identity.get('domain', '—')}")
            st.markdown(f"**Avatar:** {identity.get('avatar', '🤖')}")

            personality = data.get("personality", {})
            if personality:
                st.markdown("**Personality:**")
                for trait, val in personality.items():
                    if isinstance(val, (int, float)):
                        st.progress(float(val), text=f"{trait}: {val:.2f}")

            llm = data.get("llm", {})
            if llm:
                st.markdown(f"**Model:** {llm.get('primary_model', '—')}")

            try:
                from agentbreeding.utils.yaml_loader import parse_genome_dict
                genome = parse_genome_dict(data)
                st.success(f"Pydantic validation passed")
            except Exception as e:
                st.warning(f"Note: {e}")
    except yaml.YAMLError as e:
        st.error(f"YAML syntax error: {e}")
