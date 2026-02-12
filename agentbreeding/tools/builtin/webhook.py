"""Webhook tool plugin — calls any HTTP endpoint."""

from __future__ import annotations

from typing import Any

import httpx

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult


class WebhookTool(ToolPlugin):
    """Call any HTTP endpoint. Use for integrations, notifications, or data fetching."""

    tool_id = "webhook"
    name = "Webhook / HTTP Request"
    description = (
        "Make HTTP requests to external APIs or webhooks. Use to send notifications, "
        "fetch data from REST APIs, or trigger external workflows."
    )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to call",
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                    "default": "POST",
                },
                "body": {
                    "type": "object",
                    "description": "JSON body for POST/PUT/PATCH requests",
                },
                "headers": {
                    "type": "object",
                    "description": "Custom headers to include",
                },
            },
            "required": ["url"],
        }

    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        url = params.get("url", "")
        method = params.get("method", "POST").upper()
        body = params.get("body")
        headers = params.get("headers", {})

        if not url:
            return ToolResult(success=False, error="URL is required")

        # Merge config headers (e.g., auth tokens)
        if context and context.config:
            config_headers = context.config.get("headers", {})
            headers = {**config_headers, **headers}

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.request(
                    method=method,
                    url=url,
                    json=body if method in ("POST", "PUT", "PATCH") else None,
                    headers=headers,
                )

                try:
                    response_data = resp.json()
                except Exception:
                    response_data = resp.text

                return ToolResult(
                    success=resp.is_success,
                    data=response_data,
                    metadata={"status_code": resp.status_code, "method": method, "url": url},
                    error=None if resp.is_success else f"HTTP {resp.status_code}",
                )
        except httpx.TimeoutException:
            return ToolResult(success=False, error=f"Request to {url} timed out (30s)")
        except Exception as e:
            return ToolResult(success=False, error=f"Request failed: {e}")
