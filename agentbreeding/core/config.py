"""Platform configuration — loaded from environment variables and .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Global platform settings loaded from environment."""

    # ─── LLM Provider Keys ─────────────────────────
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    deepseek_api_key: str | None = Field(default=None, alias="DEEPSEEK_API_KEY")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    mistral_api_key: str | None = Field(default=None, alias="MISTRAL_API_KEY")

    # ─── Database ──────────────────────────────────
    mongodb_uri: str = Field(default="mongodb://localhost:27017", alias="MONGODB_URI")
    mongodb_database: str = Field(default="agentbreeding", alias="MONGODB_DATABASE")

    # ─── Redis ─────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")

    # ─── Vector Store ──────────────────────────────
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str | None = Field(default=None, alias="QDRANT_API_KEY")

    # ─── Platform Settings ─────────────────────────
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    default_llm_model: str = Field(
        default="claude-sonnet-4-5-20250514", alias="DEFAULT_LLM_MODEL"
    )
    fallback_llm_model: str = Field(default="deepseek-chat", alias="FALLBACK_LLM_MODEL")

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
    }

    def has_any_llm_key(self) -> bool:
        """Check if at least one LLM provider key is configured."""
        return any([
            self.anthropic_api_key,
            self.openai_api_key,
            self.deepseek_api_key,
            self.google_api_key,
            self.groq_api_key,
            self.mistral_api_key,
        ])


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
