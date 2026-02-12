"""Cost tracking for LLM API usage.

Tracks tokens and costs per agent, per task, and per session.
Enforces budget limits from agent genomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.cost_tracker")


@dataclass
class UsageRecord:
    """A single LLM usage record."""

    agent_id: str
    model: str
    tokens_input: int
    tokens_output: int
    tokens_total: int
    cost_usd: float
    task_type: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class CostTracker:
    """Tracks LLM costs and enforces budgets.

    Maintains per-agent and global usage counters.
    """

    def __init__(self) -> None:
        self._records: list[UsageRecord] = []
        self._agent_daily_tokens: dict[str, int] = {}
        self._agent_daily_cost: dict[str, float] = {}

    def record(
        self,
        agent_id: str,
        model: str,
        tokens_input: int,
        tokens_output: int,
        cost_usd: float,
        task_type: str = "",
    ) -> UsageRecord:
        """Record an LLM usage event."""
        tokens_total = tokens_input + tokens_output
        record = UsageRecord(
            agent_id=agent_id,
            model=model,
            tokens_input=tokens_input,
            tokens_output=tokens_output,
            tokens_total=tokens_total,
            cost_usd=cost_usd,
            task_type=task_type,
        )
        self._records.append(record)

        # Update daily counters
        self._agent_daily_tokens[agent_id] = (
            self._agent_daily_tokens.get(agent_id, 0) + tokens_total
        )
        self._agent_daily_cost[agent_id] = (
            self._agent_daily_cost.get(agent_id, 0.0) + cost_usd
        )

        return record

    def check_budget(
        self,
        agent_id: str,
        max_daily_tokens: int,
        max_daily_cost_usd: float,
        alert_threshold: float = 0.80,
    ) -> dict[str, Any]:
        """Check if an agent is within its budget.

        Returns a dict with status and details.
        """
        used_tokens = self._agent_daily_tokens.get(agent_id, 0)
        used_cost = self._agent_daily_cost.get(agent_id, 0.0)

        token_pct = used_tokens / max_daily_tokens if max_daily_tokens > 0 else 0.0
        cost_pct = used_cost / max_daily_cost_usd if max_daily_cost_usd > 0 else 0.0

        exceeded = token_pct >= 1.0 or cost_pct >= 1.0
        alert = token_pct >= alert_threshold or cost_pct >= alert_threshold

        if alert and not exceeded:
            logger.warning(
                f"Budget alert for agent {agent_id}: "
                f"tokens {token_pct:.0%}, cost {cost_pct:.0%}"
            )
        elif exceeded:
            logger.warning(
                f"Budget EXCEEDED for agent {agent_id}: "
                f"tokens {used_tokens}/{max_daily_tokens}, "
                f"cost ${used_cost:.4f}/${max_daily_cost_usd}"
            )

        return {
            "agent_id": agent_id,
            "exceeded": exceeded,
            "alert": alert,
            "tokens_used": used_tokens,
            "tokens_limit": max_daily_tokens,
            "tokens_pct": round(token_pct, 3),
            "cost_used": round(used_cost, 6),
            "cost_limit": max_daily_cost_usd,
            "cost_pct": round(cost_pct, 3),
        }

    def get_agent_usage(self, agent_id: str) -> dict[str, Any]:
        """Get usage summary for a specific agent."""
        agent_records = [r for r in self._records if r.agent_id == agent_id]
        return {
            "agent_id": agent_id,
            "total_calls": len(agent_records),
            "total_tokens": sum(r.tokens_total for r in agent_records),
            "total_cost_usd": round(sum(r.cost_usd for r in agent_records), 6),
            "models_used": list({r.model for r in agent_records}),
        }

    def get_global_usage(self) -> dict[str, Any]:
        """Get total platform usage summary."""
        return {
            "total_calls": len(self._records),
            "total_tokens": sum(r.tokens_total for r in self._records),
            "total_cost_usd": round(sum(r.cost_usd for r in self._records), 6),
            "agents_tracked": len(set(r.agent_id for r in self._records)),
            "models_used": list({r.model for r in self._records}),
        }

    def reset_daily(self) -> None:
        """Reset daily counters (called at start of each day)."""
        self._agent_daily_tokens.clear()
        self._agent_daily_cost.clear()


# Module-level singleton
_tracker: CostTracker | None = None


def get_cost_tracker() -> CostTracker:
    """Get or create the global cost tracker."""
    global _tracker
    if _tracker is None:
        _tracker = CostTracker()
    return _tracker
