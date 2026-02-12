"""Email tool plugin — draft and structure emails (sending requires integration)."""

from __future__ import annotations

from typing import Any

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult


class EmailTool(ToolPlugin):
    """Draft and structure emails. Full sending requires SMTP or provider integration."""

    tool_id = "email"
    name = "Email"
    description = (
        "Draft and structure professional emails. Use to compose outreach, "
        "follow-ups, notifications, or any email communication. "
        "Returns a structured email draft ready to send."
    )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["draft", "reply", "follow_up"],
                    "description": "Type of email action",
                },
                "to": {
                    "type": "string",
                    "description": "Recipient email address or name",
                },
                "subject": {
                    "type": "string",
                    "description": "Email subject line",
                },
                "body": {
                    "type": "string",
                    "description": "Email body content",
                },
                "context": {
                    "type": "string",
                    "description": "Context for the email (e.g., previous conversation, purpose)",
                },
                "tone": {
                    "type": "string",
                    "enum": ["professional", "casual", "formal", "friendly"],
                    "default": "professional",
                },
            },
            "required": ["action", "to", "subject", "body"],
        }

    @property
    def requires_config(self) -> bool:
        return True

    @property
    def config_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "provider": {"type": "string", "enum": ["gmail", "outlook", "sendgrid", "smtp"]},
                "from_address": {"type": "string"},
            },
        }

    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        action = params.get("action", "draft")
        to = params.get("to", "")
        subject = params.get("subject", "")
        body = params.get("body", "")
        tone = params.get("tone", "professional")

        if not to or not subject or not body:
            return ToolResult(success=False, error="to, subject, and body are required")

        config = context.config if context else {}
        from_address = config.get("from_address", "noreply@agentbreeding.dev")

        email = {
            "action": action,
            "from": from_address,
            "to": to,
            "subject": subject,
            "body": body,
            "tone": tone,
            "status": "drafted",
        }

        # In production, this would send via SMTP/API
        # For now, return the structured draft
        return ToolResult(
            success=True,
            data=email,
            metadata={"action": action, "provider": config.get("provider", "draft_only")},
        )
