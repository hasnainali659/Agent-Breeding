"""Tool Registry — discovers, registers, and manages tool plugins.

Provides lookup by ID, permission checking, and rate limiting.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult
from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.tools")


class ToolNotFoundError(Exception):
    """Raised when a tool plugin is not found."""
    pass


class ToolPermissionError(Exception):
    """Raised when an agent lacks permission for a tool action."""
    pass


class ToolRateLimitError(Exception):
    """Raised when tool rate limit is exceeded."""
    pass


class ToolRegistry:
    """Central registry for all available tool plugins.

    Manages built-in and custom plugins, provides lookup and execution.
    """

    def __init__(self) -> None:
        self._plugins: dict[str, ToolPlugin] = {}
        self._call_counts: dict[str, dict[str, int]] = {}  # agent_id -> tool_id -> count

    def register(self, plugin: ToolPlugin) -> None:
        """Register a tool plugin."""
        self._plugins[plugin.tool_id] = plugin
        logger.info(f"Registered tool: {plugin.tool_id} ({plugin.name})")

    def unregister(self, tool_id: str) -> None:
        """Unregister a tool plugin."""
        self._plugins.pop(tool_id, None)

    def get(self, tool_id: str) -> ToolPlugin:
        """Get a registered tool by ID."""
        if tool_id not in self._plugins:
            raise ToolNotFoundError(f"Tool not found: {tool_id}")
        return self._plugins[tool_id]

    def list_tools(self) -> list[ToolPlugin]:
        """List all registered tools."""
        return list(self._plugins.values())

    def list_ids(self) -> list[str]:
        """List all registered tool IDs."""
        return list(self._plugins.keys())

    def has(self, tool_id: str) -> bool:
        """Check if a tool is registered."""
        return tool_id in self._plugins

    async def execute(
        self,
        tool_id: str,
        params: dict[str, Any],
        context: ToolContext,
    ) -> ToolResult:
        """Execute a tool with permission and rate limit checking.

        Args:
            tool_id: Tool to execute.
            params: Parameters for the tool.
            context: Agent context with permissions.

        Returns:
            ToolResult from the plugin.

        Raises:
            ToolNotFoundError: If tool doesn't exist.
            ToolPermissionError: If agent lacks permissions.
            ToolRateLimitError: If rate limit exceeded.
        """
        plugin = self.get(tool_id)

        # Check rate limit
        agent_calls = self._call_counts.setdefault(context.agent_id, {})
        current = agent_calls.get(tool_id, 0)
        if current >= context.rate_limit:
            raise ToolRateLimitError(
                f"Rate limit exceeded for tool '{tool_id}': "
                f"{current}/{context.rate_limit} calls/hour"
            )

        # Execute
        try:
            result = await plugin.execute(params, context)
            agent_calls[tool_id] = current + 1
            return result
        except Exception as e:
            logger.error(f"Tool {tool_id} execution failed: {e}")
            return ToolResult(success=False, error=str(e))

    def get_function_schemas(self, tool_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """Get OpenAI-compatible function schemas for tools.

        Args:
            tool_ids: Specific tools to include. None = all tools.

        Returns:
            List of function calling schemas.
        """
        schemas: list[dict[str, Any]] = []
        ids = tool_ids or list(self._plugins.keys())
        for tid in ids:
            if tid in self._plugins:
                schemas.append(self._plugins[tid].to_function_schema())
        return schemas

    def reset_rate_limits(self) -> None:
        """Reset all rate limit counters (call hourly or daily)."""
        self._call_counts.clear()

    def load_builtin_plugins(self) -> None:
        """Load all built-in plugins from the builtin/ directory."""
        from agentbreeding.tools.builtin.web_search import WebSearchTool
        from agentbreeding.tools.builtin.webhook import WebhookTool
        from agentbreeding.tools.builtin.calculator import CalculatorTool
        from agentbreeding.tools.builtin.email import EmailTool
        from agentbreeding.tools.builtin.code_executor import CodeExecutorTool

        for plugin_cls in [WebSearchTool, WebhookTool, CalculatorTool, EmailTool, CodeExecutorTool]:
            self.register(plugin_cls())

    def load_plugin_from_file(self, path: str | Path) -> ToolPlugin | None:
        """Load a custom plugin from a Python file.

        The file must contain a class that inherits from ToolPlugin.

        Args:
            path: Path to the .py plugin file.

        Returns:
            Loaded and registered ToolPlugin, or None on failure.
        """
        path = Path(path)
        if not path.exists() or not path.suffix == ".py":
            logger.error(f"Plugin file not found or not .py: {path}")
            return None

        try:
            module_name = f"agentbreeding_plugin_{path.stem}"
            spec = importlib.util.spec_from_file_location(module_name, str(path))
            if not spec or not spec.loader:
                return None

            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)

            # Find ToolPlugin subclass in the module
            for attr_name in dir(module):
                attr = getattr(module, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, ToolPlugin)
                    and attr is not ToolPlugin
                ):
                    plugin = attr()
                    self.register(plugin)
                    return plugin

            logger.warning(f"No ToolPlugin subclass found in {path}")
            return None

        except Exception as e:
            logger.error(f"Failed to load plugin from {path}: {e}")
            return None


# Module-level singleton
_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    """Get or create the global tool registry."""
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
    return _registry
