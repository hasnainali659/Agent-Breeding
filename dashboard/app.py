"""agentbreeding Dashboard — Streamlit multi-page application.

Run with: streamlit run dashboard/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="agentbreeding",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Home Page ─────────────────────────────────────────────────────────

st.sidebar.title("🧬 agentbreeding")
st.sidebar.caption("The AI Agent Breeding Platform")
st.sidebar.divider()

st.title("🧬 agentbreeding Dashboard")
st.markdown("**The AI Agent Breeding Platform** — Create, Breed & Evolve AI Agents")

st.divider()

# Quick stats
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Active Agents", "—", help="Agents in production")
with col2:
    st.metric("Total Bred", "—", help="Total offspring created")
with col3:
    st.metric("Avg Fitness", "—", help="Average fitness across active agents")
with col4:
    st.metric("Eval Tasks", "22", help="Built-in evaluation tasks")

st.divider()

# Quick actions
st.subheader("Quick Actions")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""
    **🤖 Create Agent**

    Start from a template or upload a genome YAML.

    👈 Go to **Agents** page
    """)
with col2:
    st.markdown("""
    **🔬 Breed Agents**

    Combine two agents to create a hybrid offspring.

    👈 Go to **Breeding Lab** page
    """)
with col3:
    st.markdown("""
    **📈 Run Evolution**

    Automatically breed, evaluate, and select the best agents.

    👈 Go to **Evolution** page
    """)

st.divider()

st.subheader("Getting Started")
st.markdown("""
1. **Create 2+ agents** from templates (Sales Closer, Marketing Copywriter, Help Desk)
2. **Evaluate them** to get baseline fitness scores
3. **Breed a hybrid** — combine the best traits from two domains
4. **Compare** parent vs offspring to see improvement
5. **Run evolution** to automatically improve agents over generations
""")

st.info(
    "💡 **Tip:** Use the CLI for quick operations: "
    "`agentbreeding agent create --template sales/closer`"
)
