"""LLM Gateway — unified interface to all LLM providers via LiteLLM.

Handles model routing, fallback, cost tracking, and streaming.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import litellm
from litellm import acompletion, completion_cost

from agentbreeding.core.config import get_settings


# Suppress LiteLLM's verbose logging by default
litellm.suppress_debug_info = True


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""

    content: str
    model: str
    tokens_input: int = 0
    tokens_output: int = 0
    tokens_total: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    finish_reason: str = ""
    raw_response: Any = field(default=None, repr=False)


class LLMGateway:
    """Unified LLM gateway with fallback and cost tracking.

    All LLM calls in the platform go through this gateway.
    Supports any model provider that LiteLLM supports.
    """

    # Auto-routing rules: task type -> model tier
    AUTO_ROUTING: dict[str, str] = {
        # Customer-facing, high-stakes
        "sales_conversation": "premium",
        "support_escalation": "premium",
        "partnership_negotiation": "premium",
        # Creative content
        "content_creation": "premium",
        "copywriting": "premium",
        # Analytical / bulk
        "data_analysis": "budget",
        "market_research": "budget",
        "report_generation": "budget",
        # Quick decisions
        "intent_classification": "fast",
        "lead_scoring": "fast",
        "sentiment_analysis": "fast",
        # Evaluation / judging
        "llm_judge_eval": "premium",
    }

    # Model tier to default model mapping
    MODEL_TIERS: dict[str, str] = {
        "premium": "claude-sonnet-4-5-20250514",
        "standard": "gpt-4o",
        "budget": "deepseek-chat",
        "fast": "gemini/gemini-2.0-flash",
    }

    def __init__(self) -> None:
        self._settings = get_settings()
        self._set_api_keys()

        # Track cumulative costs for this session
        self.session_tokens: int = 0
        self.session_cost_usd: float = 0.0
        self.session_calls: int = 0

    def _set_api_keys(self) -> None:
        """Set API keys in environment for LiteLLM."""
        import os

        key_map = {
            "ANTHROPIC_API_KEY": self._settings.anthropic_api_key,
            "OPENAI_API_KEY": self._settings.openai_api_key,
            "DEEPSEEK_API_KEY": self._settings.deepseek_api_key,
            "GOOGLE_API_KEY": self._settings.google_api_key,
            "GROQ_API_KEY": self._settings.groq_api_key,
            "MISTRAL_API_KEY": self._settings.mistral_api_key,
        }
        for env_var, value in key_map.items():
            if value:
                os.environ[env_var] = value

    def resolve_model(
        self,
        model: str | None = None,
        task_type: str | None = None,
    ) -> str:
        """Resolve which model to use based on explicit model, task type, or defaults.

        Priority:
        1. Explicit model name (pass-through)
        2. Task-type auto-routing
        3. Platform default
        """
        if model:
            return model

        if task_type and task_type in self.AUTO_ROUTING:
            tier = self.AUTO_ROUTING[task_type]
            return self.MODEL_TIERS.get(tier, self._settings.default_llm_model)

        return self._settings.default_llm_model

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        fallback_model: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Send a completion request to the LLM.

        Handles model resolution, fallback, and cost tracking.

        Args:
            messages: Chat messages in OpenAI format [{"role": "...", "content": "..."}].
            model: Explicit model to use (overrides auto-routing).
            task_type: Task type for auto-routing (e.g., "sales_conversation").
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.
            top_p: Nucleus sampling parameter.
            fallback_model: Model to use if primary fails.
            **kwargs: Additional parameters passed to litellm.

        Returns:
            LLMResponse with content, tokens, cost, and latency.
        """
        resolved_model = self.resolve_model(model, task_type)
        fallback = fallback_model or self._settings.fallback_llm_model

        start_time = time.monotonic()

        try:
            response = await acompletion(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                **kwargs,
            )
        except Exception as primary_error:
            # Try fallback model
            if fallback and fallback != resolved_model:
                try:
                    response = await acompletion(
                        model=fallback,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_p=top_p,
                        **kwargs,
                    )
                    resolved_model = fallback
                except Exception as fallback_error:
                    raise RuntimeError(
                        f"Both primary ({resolved_model}) and fallback ({fallback}) failed.\n"
                        f"Primary: {primary_error}\n"
                        f"Fallback: {fallback_error}"
                    ) from fallback_error
            else:
                raise

        latency_ms = int((time.monotonic() - start_time) * 1000)

        # Extract response data
        choice = response.choices[0]
        content = choice.message.content or ""
        usage = response.usage

        tokens_input = usage.prompt_tokens if usage else 0
        tokens_output = usage.completion_tokens if usage else 0
        tokens_total = usage.total_tokens if usage else 0

        # Calculate cost
        try:
            cost = completion_cost(completion_response=response)
        except Exception:
            cost = 0.0

        # Update session tracking
        self.session_tokens += tokens_total
        self.session_cost_usd += cost
        self.session_calls += 1

        return LLMResponse(
            content=content,
            model=resolved_model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            tokens_total=tokens_total,
            cost_usd=cost,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason or "",
            raw_response=response,
        )

    async def complete_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        task_type: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a completion response token by token.

        Yields content chunks as they arrive.
        """
        resolved_model = self.resolve_model(model, task_type)

        response = await acompletion(
            model=resolved_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **kwargs,
        )

        async for chunk in response:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def get_session_stats(self) -> dict[str, Any]:
        """Get cumulative stats for this gateway session."""
        return {
            "total_calls": self.session_calls,
            "total_tokens": self.session_tokens,
            "total_cost_usd": round(self.session_cost_usd, 6),
        }


# ─── Module-level singleton ──────────────────────────────────────────

_gateway: LLMGateway | None = None


def get_llm_gateway() -> LLMGateway:
    """Get or create the global LLM gateway instance."""
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway
