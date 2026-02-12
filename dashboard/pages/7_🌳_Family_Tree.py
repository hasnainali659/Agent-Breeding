"""Family Tree — lineage visualization."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Family Tree | agentbreeding", page_icon="🌳", layout="wide")
st.title("🌳 Family Tree")

agent_id = st.text_input("Enter Agent ID to view its family tree")

if agent_id:
    try:
        from agentbreeding.core.database import Database
        from agentbreeding.core.lineage_tracker import LineageTracker

        Database.connect()
        tree = asyncio.run(LineageTracker().build_tree(agent_id))

        if not tree.nodes:
            st.warning("No lineage data found.")
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Agents", tree.total_agents)
            with col2:
                st.metric("Max Generation", f"G{tree.max_generation}")
            with col3:
                roots = [n for n in tree.nodes.values() if not n.parent_ids]
                st.metric("Root Ancestors", len(roots))

            st.divider()
            st.code(tree.to_ascii(), language=None)

            st.divider()
            for gen in range(tree.max_generation + 1):
                nodes = tree.get_generation(gen)
                if nodes:
                    st.markdown(f"**Generation {gen}**")
                    for node in nodes:
                        fitness = f" | Fitness: {node.fitness_score:.3f}" if node.fitness_score else ""
                        icon = {"active": "🟢", "archived": "🟡", "retired": "🔴"}.get(node.status, "⚪")
                        st.text(f"  {icon} {node.name} ({node.agent_id[:16]}...){fitness}")
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Enter an agent ID above to view its lineage.")
