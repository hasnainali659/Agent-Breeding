"""ToolPlugin base class — the interface all tool plugins must implement.

Anyone can create a plugin by extending ToolPlugin and registering it.
Plugins are invoked by the agent runtime during function calling.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ToolPlugin(ABC):
    """Base class for all agentbreeding tool plugins.

    Subclass this to create custom tools that agents can invoke.
    """

    @property
    @abstractmethod
    def tool_id(self) -> str:
        """Unique identifier for this tool (e.g., 'web_search', 'email')."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable display name."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """Description for LLM function calling — tells the model when to use this tool."""
        ...

    @property
    @abstractmethod
    def parameters_schema(self) -> dict[str, Any]:
        """JSON Schema for the tool's input parameters.

        This is sent to the LLM as the function schema for function calling.
        """
        ...

    @abstractmethod
    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        """Execute the tool with given parameters.

        Args:
            params: Validated parameters matching parameters_schema.
            context: Execution context (agent info, permissions, etc.).

        Returns:
            ToolResult with output data.
        """
        ...

    @property
    def available_permissions(self) -> list[str]:
        """Permission levels this tool supports."""
        return ["read", "write", "execute"]

    @property
    def rate_limit_default(self) -> int:
        """Default rate limit (calls per hour)."""
        return 100

    @property
    def requires_config(self) -> bool:
        """Whether this tool needs configuration (API keys, etc.) before use."""
        return False

    @property
    def config_schema(self) -> dict[str, Any] | None:
        """JSON Schema for tool configuration. None if no config needed."""
        return None

    def to_function_schema(self) -> dict[str, Any]:
        """Convert to OpenAI-compatible function calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.tool_id,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }

    async def validate_config(self, config: dict[str, Any]) -> bool:
        """Validate tool configuration. Override for custom validation."""
        return True

    async def health_check(self) -> bool:
        """Check if the tool is operational. Override for connectivity tests."""
        return True


class ToolContext:
    """Context passed to tool execution — agent info, permissions, config."""

    def __init__(
        self,
        agent_id: str,
        agent_name: str = "",
        permissions: list[str] | None = None,
        config: dict[str, Any] | None = None,
        rate_limit: int = 100,
    ):
        self.agent_id = agent_id
        self.agent_name = agent_name
        self.permissions = permissions or ["read"]
        self.config = config or {}
        self.rate_limit = rate_limit

    def has_permission(self, permission: str) -> bool:
        """Check if the agent has a specific permission for this tool."""
        return permission in self.permissions


class ToolResult:
    """Result returned from tool execution."""

    def __init__(
        self,
        success: bool,
        data: Any = None,
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.success = success
        self.data = data
        self.error = error
        self.metadata = metadata or {}

    def to_str(self) -> str:
        """Convert to string for LLM consumption."""
        if self.success:
            if isinstance(self.data, str):
                return self.data
            elif isinstance(self.data, dict):
                import json
                return json.dumps(self.data, indent=2, default=str)
            elif isinstance(self.data, list):
                import json
                return json.dumps(self.data, indent=2, default=str)
            return str(self.data)
        return f"[Tool Error] {self.error}"

    def __repr__(self) -> str:
        status = "success" if self.success else "error"
        return f"ToolResult({status}, data_type={type(self.data).__name__})"
