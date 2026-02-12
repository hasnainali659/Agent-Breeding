"""Breeding Lab — visual interface for breeding agents."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Breeding Lab | agentbreeding", page_icon="🔬", layout="wide")
st.title("🔬 Breeding Lab")
st.caption("Select parent agents and breed hybrid offspring")


def get_agents() -> dict[str, str]:
    try:
        from agentbreeding.core.database import Database
        from agentbreeding.core.registry import AgentRegistry
        Database.connect()
        registry = AgentRegistry()
        agents = asyncio.run(registry.list(limit=100))
        return {a.identity.agent_id: f"{a.identity.avatar} {a.identity.name} (G{a.versioning.generation})" for a in agents}
    except Exception:
        return {}


method = st.radio("Breeding Method", ["Crossover", "Mutation", "Fusion"], horizontal=True)
agents = get_agents()

if method == "Crossover":
    if len(agents) < 2:
        st.warning("Need at least 2 agents. Create agents first on the Agents page.")
    else:
        ids = list(agents.keys())
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Parent A (Dominant)")
            pa = st.selectbox("Parent A", ids, format_func=lambda x: agents[x], key="pa")
        with col2:
            st.subheader("Parent B")
            remaining = [i for i in ids if i != pa]
            pb = st.selectbox("Parent B", remaining, format_func=lambda x: agents[x], key="pb")

        st.divider()
        col1, col2, col3 = st.columns(3)
        with col1:
            strategy = st.selectbox("Strategy", ["dominant", "uniform"])
        with col2:
            dominance = st.slider("Dominance Weight", 0.5, 0.95, 0.6, 0.05)
        with col3:
            mutation = st.slider("Mutation Rate", 0.0, 0.5, 0.15, 0.05)

        if st.button("🧬 Breed Offspring", type="primary", use_container_width=True):
            with st.spinner("Breeding..."):
                try:
                    from agentbreeding.breeding.engine import BreedingEngine
                    from agentbreeding.models.breeding import BreedingStrategy, CrossoverConfig
                    config = CrossoverConfig(parent_a_id=pa, parent_b_id=pb, strategy=BreedingStrategy(strategy), dominant_parent=pa, dominance_weight=dominance, mutation_rate=mutation)
                    engine = BreedingEngine()
                    offspring, result = asyncio.run(engine.crossover(config))
                    st.success(f"Offspring: {offspring.identity.avatar} **{offspring.identity.name}**")
                    st.json({"id": offspring.identity.agent_id, "generation": offspring.versioning.generation, "capabilities": offspring.capabilities.primary, "mutations": len(result.mutations_applied)})
                except Exception as e:
                    st.error(f"Breeding failed: {e}")

elif method == "Mutation":
    if not agents:
        st.warning("No agents available.")
    else:
        ids = list(agents.keys())
        parent = st.selectbox("Select Parent", ids, format_func=lambda x: agents[x])
        rate = st.slider("Mutation Rate", 0.0, 0.5, 0.15, 0.05, key="mut_rate")
        if st.button("🔀 Create Mutant", type="primary"):
            with st.spinner("Mutating..."):
                try:
                    from agentbreeding.breeding.engine import BreedingEngine
                    from agentbreeding.models.breeding import MutationConfig
                    config = MutationConfig(parent_id=parent, mutation_rate=rate)
                    engine = BreedingEngine()
                    offspring, result = asyncio.run(engine.mutate(config))
                    st.success(f"Mutant: {offspring.identity.name}")
                    for m in result.mutations_applied:
                        st.text(f"  • {m.type.value}: {m.detail}")
                except Exception as e:
                    st.error(f"Mutation failed: {e}")

elif method == "Fusion":
    if len(agents) < 3:
        st.warning("Need at least 3 agents for fusion.")
    else:
        ids = list(agents.keys())
        selected = st.multiselect("Select 3-6 Parents", ids, format_func=lambda x: agents[x], max_selections=6)
        if len(selected) >= 3 and st.button("⚡ Fuse", type="primary"):
            with st.spinner("Fusing..."):
                try:
                    from agentbreeding.breeding.engine import BreedingEngine
                    from agentbreeding.models.breeding import FusionConfig
                    w = round(1.0 / len(selected), 2)
                    weights = [w] * len(selected)
                    weights[0] = round(1.0 - sum(weights[1:]), 2)
                    config = FusionConfig(parent_ids=selected, weights=weights)
                    engine = BreedingEngine()
                    offspring, result = asyncio.run(engine.fuse(config))
                    st.success(f"Fusion: {offspring.identity.name}")
                except Exception as e:
                    st.error(f"Fusion failed: {e}")
