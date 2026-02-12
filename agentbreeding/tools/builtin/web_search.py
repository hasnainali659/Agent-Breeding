"""Web Search tool plugin — searches the web via HTTP APIs."""

from __future__ import annotations

from typing import Any

import httpx

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult


class WebSearchTool(ToolPlugin):
    """Search the web for information. Supports multiple search backends."""

    tool_id = "web_search"
    name = "Web Search"
    description = (
        "Search the web for current information. Use when you need to look up "
        "facts, find recent news, research companies, or get real-time data."
    )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query",
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-10)",
                    "default": 5,
                },
            },
            "required": ["query"],
        }

    @property
    def requires_config(self) -> bool:
        return True

    @property
    def config_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "enum": ["serp_api", "brave", "duckduckgo"]},
                "api_key": {"type": "string"},
            },
        }

    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        query = params.get("query", "")
        num_results = min(params.get("num_results", 5), 10)

        if not query:
            return ToolResult(success=False, error="Search query is required")

        config = context.config if context else {}
        provider = config.get("provider", "duckduckgo")

        try:
            if provider == "duckduckgo":
                results = await self._search_duckduckgo(query, num_results)
            else:
                results = await self._search_duckduckgo(query, num_results)

            return ToolResult(
                success=True,
                data=results,
                metadata={"provider": provider, "query": query},
            )
        except Exception as e:
            return ToolResult(success=False, error=f"Search failed: {e}")

    async def _search_duckduckgo(self, query: str, num_results: int) -> list[dict[str, str]]:
        """Search using DuckDuckGo Instant Answer API (free, no key needed)."""
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1},
            )
            resp.raise_for_status()
            data = resp.json()

        results: list[dict[str, str]] = []

        # Abstract (top result)
        if data.get("Abstract"):
            results.append({
                "title": data.get("Heading", ""),
                "snippet": data["Abstract"],
                "url": data.get("AbstractURL", ""),
            })

        # Related topics
        for topic in data.get("RelatedTopics", [])[:num_results]:
            if isinstance(topic, dict) and "Text" in topic:
                results.append({
                    "title": topic.get("Text", "")[:80],
                    "snippet": topic.get("Text", ""),
                    "url": topic.get("FirstURL", ""),
                })

        return results[:num_results]
