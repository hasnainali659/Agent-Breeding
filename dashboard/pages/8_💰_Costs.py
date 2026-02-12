"""Cost tracking page."""

import streamlit as st

st.set_page_config(page_title="Costs | agentbreeding", page_icon="💰", layout="wide")
st.title("💰 Cost Tracking")

try:
    from agentbreeding.utils.cost_tracker import get_cost_tracker
    usage = get_cost_tracker().get_global_usage()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("API Calls", usage["total_calls"])
    with col2:
        st.metric("Tokens", f"{usage['total_tokens']:,}")
    with col3:
        st.metric("Cost", f"${usage['total_cost_usd']:.4f}")
    with col4:
        st.metric("Models", len(usage["models_used"]))
except Exception:
    st.info("Cost data is tracked per-session. Use agents to see data here.")

st.divider()
st.subheader("Cost Optimization Tips")
st.markdown("""
- Use **DeepSeek** for analytical tasks (80% cheaper than Claude)
- Use **Gemini Flash** for classification and scoring
- Run evals with **"quick"** suite during development
- Set `max_per_task_tokens` in agent budgets to cap costs
""")
