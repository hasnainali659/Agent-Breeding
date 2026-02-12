"""Evolution Manager — run epochs and monitor population."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Evolution | agentbreeding", page_icon="📈", layout="wide")
st.title("📈 Evolution Manager")

tab_run, tab_status = st.tabs(["Run Evolution", "Population Status"])

with tab_run:
    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochs", 1, 20, 1)
    with col2:
        offspring = st.number_input("Offspring per epoch", 1, 20, 5)
    with col3:
        selection = st.selectbox("Selection", ["tournament", "rank", "fitness_proportionate"])

    col1, col2 = st.columns(2)
    with col1:
        suite = st.selectbox("Eval Suite", ["quick", "all", "sales_standard"])
    with col2:
        mutation = st.slider("Mutation Rate", 0.0, 0.5, 0.15, 0.05)

    if st.button("🧬 Run Evolution", type="primary", use_container_width=True):
        try:
            from agentbreeding.core.database import Database
            from agentbreeding.evolution.epoch import EpochConfig, EpochManager

            Database.connect()
            config = EpochConfig(offspring_per_epoch=offspring, selection_method=selection, task_suite=suite, base_mutation_rate=mutation)
            manager = EpochManager()

            progress = st.progress(0)
            for i in range(1, epochs + 1):
                progress.progress(i / epochs, text=f"Epoch {i}/{epochs}")
                result = asyncio.run(manager.run_epoch(i, config))
                st.success(f"Epoch {i}: bred {result.offspring_bred}, best={result.best_fitness:.3f}, avg={result.avg_fitness:.3f}")
            progress.progress(1.0, text="Complete!")
        except Exception as e:
            st.error(f"Evolution failed: {e}")

with tab_status:
    try:
        from agentbreeding.core.database import Database
        from agentbreeding.evolution.population import PopulationManager

        Database.connect()
        stats = asyncio.run(PopulationManager().get_stats())

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Active", stats.active)
        with col2:
            st.metric("Archived", stats.archived)
        with col3:
            st.metric("Retired", stats.retired)
        with col4:
            st.metric("Total", stats.total)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Avg Fitness", f"{stats.avg_fitness:.3f}")
        with col2:
            st.metric("Best Fitness", f"{stats.best_fitness:.3f}")
        with col3:
            st.metric("Avg Generation", f"G{stats.avg_generation:.1f}")

        st.markdown(f"**Evolution Ready:** {'🟢 Yes' if stats.active >= 2 else '🔴 No (need 2+ scored agents)'}")
    except Exception as e:
        st.warning(f"Could not load population: {e}")
