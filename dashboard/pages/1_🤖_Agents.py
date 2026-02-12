"""Agents page — browse, create, and manage agents."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Agents | agentbreeding", page_icon="🤖", layout="wide")
st.title("🤖 Agents")

tab_list, tab_create = st.tabs(["Browse Agents", "Create New Agent"])

with tab_list:
    col1, col2 = st.columns(2)
    with col1:
        domain_filter = st.selectbox("Filter by Domain", ["All", "sales", "marketing", "support", "research", "ops", "dev"])
    with col2:
        status_filter = st.selectbox("Filter by Status", ["All", "active", "archived", "retired", "draft"])

    try:
        from agentbreeding.core.database import Database
        from agentbreeding.core.registry import AgentRegistry

        Database.connect()
        registry = AgentRegistry()
        agents = asyncio.run(
            registry.list(
                domain=domain_filter if domain_filter != "All" else None,
                status=status_filter if status_filter != "All" else None,
            )
        )

        if not agents:
            st.info("No agents found. Create one using the 'Create New Agent' tab.")
        else:
            for agent in agents:
                with st.expander(
                    f"{agent.identity.avatar} **{agent.identity.name}** — "
                    f"{agent.identity.domain.value} | G{agent.versioning.generation} | "
                    f"Fitness: {agent.fitness_score or '—'}"
                ):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.code(agent.identity.agent_id, language=None)
                        st.text(f"Model: {agent.llm.primary_model}")
                        st.text(f"Status: {agent.status.value}")
                        st.text(f"Tags: {', '.join(agent.identity.tags)}")
                    with col2:
                        st.text(f"Primary: {', '.join(agent.capabilities.primary[:5])}")
                        st.text(f"Temperature: {agent.llm.temperature}")
                        st.text(f"Breedable: {'Yes' if agent.breeding.breedable else 'No'}")
                    st.text(f"Description: {agent.identity.description}")

            st.caption(f"Total: {len(agents)} agent(s)")
    except Exception as e:
        st.warning(f"Could not load agents: {e}")
        st.info("Make sure MongoDB is running.")

with tab_create:
    st.markdown("### Create from Template")
    templates = {
        "sales/closer": "💰 Sales Closer — Converts leads into customers",
        "marketing/copywriter": "✍️ Marketing Copywriter — Creates compelling copy",
        "support/help-desk": "🎧 Help Desk Agent — Resolves customer issues",
    }
    template = st.selectbox("Choose a template", list(templates.keys()), format_func=lambda x: templates[x])

    if st.button("Create Agent", type="primary"):
        try:
            from pathlib import Path
            from agentbreeding.core.database import Database
            from agentbreeding.core.registry import AgentRegistry

            Database.connect()
            registry = AgentRegistry()
            template_path = Path(__file__).parent.parent / "templates" / f"{template}.yaml"
            agent = asyncio.run(registry.create_from_yaml(template_path))
            st.success(f"Created: {agent.identity.avatar} **{agent.identity.name}** (`{agent.identity.agent_id}`)")
        except Exception as e:
            st.error(f"Failed: {e}")
