"""Settings page."""

import os
import streamlit as st

st.set_page_config(page_title="Settings | agentbreeding", page_icon="⚙️", layout="wide")
st.title("⚙️ Settings")

tab_llm, tab_api, tab_db = st.tabs(["LLM Providers", "API Keys", "Database"])

with tab_llm:
    st.subheader("LLM Provider Status")
    providers = [
        ("Anthropic (Claude)", "ANTHROPIC_API_KEY"),
        ("OpenAI (GPT)", "OPENAI_API_KEY"),
        ("DeepSeek", "DEEPSEEK_API_KEY"),
        ("Google (Gemini)", "GOOGLE_API_KEY"),
        ("Groq", "GROQ_API_KEY"),
        ("Mistral", "MISTRAL_API_KEY"),
    ]
    for name, env_var in providers:
        configured = bool(os.environ.get(env_var, ""))
        status = "🟢 Configured" if configured else "🔴 Not set"
        st.text(f"{name}: {status} ({env_var})")
    st.info("Configure keys in your .env file.")

with tab_api:
    st.subheader("Generate Platform API Key")
    org_id = st.text_input("Organization ID", value="default")
    if st.button("Generate Key"):
        from agentbreeding.api.auth import generate_api_key
        key = generate_api_key(org_id)
        st.code(key, language=None)
        st.warning("Save this key — it cannot be retrieved later.")

with tab_db:
    st.subheader("Database Configuration")
    try:
        from agentbreeding.core.config import get_settings
        s = get_settings()
        st.text(f"MongoDB: {s.mongodb_uri}")
        st.text(f"Database: {s.mongodb_database}")
        st.text(f"Redis: {s.redis_url}")
        st.text(f"Qdrant: {s.qdrant_url}")
    except Exception as e:
        st.warning(f"Could not load: {e}")
