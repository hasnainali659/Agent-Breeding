"""Leaderboard — agent rankings by fitness."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Leaderboard | agentbreeding", page_icon="🏆", layout="wide")
st.title("🏆 Leaderboard")

col1, col2 = st.columns(2)
with col1:
    domain = st.selectbox("Domain", ["All", "sales", "marketing", "support", "research", "ops", "dev"])
with col2:
    limit = st.slider("Show top", 5, 50, 20)

try:
    from agentbreeding.core.database import Database
    from agentbreeding.evaluation.leaderboard import Leaderboard

    Database.connect()
    lb = Leaderboard()
    entries = asyncio.run(
        lb.get_rankings(domain=domain if domain != "All" else None, limit=limit)
    )

    if not entries:
        st.info("No ranked agents yet. Run an evaluation first on the Eval Arena page.")
    else:
        for entry in entries:
            medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(entry.rank, f"#{entry.rank}")
            fitness_color = "green" if entry.fitness_score >= 0.7 else ("orange" if entry.fitness_score >= 0.4 else "red")
            col1, col2, col3, col4, col5 = st.columns([1, 4, 2, 1, 2])
            with col1:
                st.markdown(f"**{medal}**")
            with col2:
                st.text(entry.agent_name)
            with col3:
                st.text(entry.domain)
            with col4:
                st.text(f"G{entry.generation}")
            with col5:
                st.markdown(f"**:{fitness_color}[{entry.fitness_score:.3f}]**")
except Exception as e:
    st.warning(f"Could not load leaderboard: {e}")
