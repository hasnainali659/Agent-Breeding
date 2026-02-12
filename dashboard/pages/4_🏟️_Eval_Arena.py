"""Eval Arena — run evaluations and browse tasks."""

import asyncio
import streamlit as st

st.set_page_config(page_title="Eval Arena | agentbreeding", page_icon="🏟️", layout="wide")
st.title("🏟️ Evaluation Arena")

tab_run, tab_tasks = st.tabs(["Run Evaluation", "Browse Tasks"])

with tab_run:
    col1, col2 = st.columns(2)
    with col1:
        suite = st.selectbox("Task Suite", ["quick", "all", "sales_standard", "marketing_standard", "support_standard"])
    with col2:
        agent_input = st.text_input("Agent IDs (comma-separated, or 'all')", value="all")

    if st.button("▶️ Run Evaluation", type="primary"):
        with st.spinner(f"Running '{suite}' evaluation..."):
            try:
                from agentbreeding.core.database import Database
                from agentbreeding.core.registry import AgentRegistry
                from agentbreeding.evaluation.arena import EvalArena

                Database.connect()
                registry = AgentRegistry()
                arena = EvalArena(registry=registry)

                if agent_input.strip().lower() == "all":
                    agents = asyncio.run(registry.list(status="active"))
                    ids = [a.identity.agent_id for a in agents]
                else:
                    ids = [x.strip() for x in agent_input.split(",") if x.strip()]

                if not ids:
                    st.warning("No agents to evaluate.")
                else:
                    run = asyncio.run(arena.evaluate(ids, task_suite=suite))
                    st.success(f"Done: {len(run.fitness_scores)} agents, {run.task_count} tasks, ${run.total_cost_usd:.4f}")

                    for fs in sorted(run.fitness_scores, key=lambda f: f.overall, reverse=True):
                        col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                        with col1:
                            st.text(fs.agent_id[:24])
                        with col2:
                            st.metric("Fitness", f"{fs.overall:.3f}")
                        with col3:
                            st.metric("Quality", f"{fs.breakdown.quality:.3f}")
                        with col4:
                            st.metric("Cost", f"${fs.total_cost_usd:.4f}")
            except Exception as e:
                st.error(f"Evaluation failed: {e}")

with tab_tasks:
    from agentbreeding.evaluation.task_loader import load_builtin_tasks
    tasks = load_builtin_tasks()
    domains = sorted(set(t.domain for t in tasks))
    domain_filter = st.selectbox("Filter by Domain", ["All"] + domains)
    filtered = [t for t in tasks if domain_filter == "All" or t.domain == domain_filter]
    st.caption(f"{len(filtered)} tasks")
    for task in filtered:
        badge = {"easy": "🟢", "medium": "🟡", "hard": "🔴"}.get(task.difficulty.value, "⚪")
        with st.expander(f"{badge} **{task.id}** — {task.description}"):
            st.text(f"Domain: {task.domain} | Difficulty: {task.difficulty.value}")
            st.markdown(f"**Input:** {task.input.message}")
            if task.evaluation.judge_criteria:
                for c in task.evaluation.judge_criteria:
                    st.text(f"  • {c.name} ({c.weight:.0%}): {c.description}")
