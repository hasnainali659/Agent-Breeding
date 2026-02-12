"""Tools REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from agentbreeding.api.auth import get_current_org
from agentbreeding.tools.registry import ToolNotFoundError, get_tool_registry

router = APIRouter(prefix="/tools", tags=["Tools"])


@router.get("")
async def list_tools() -> list[dict[str, Any]]:
    """List all available tool plugins."""
    registry = get_tool_registry()
    registry.load_builtin_plugins()
    return [
        {
            "tool_id": t.tool_id,
            "name": t.name,
            "description": t.description,
            "requires_config": t.requires_config,
            "permissions": t.available_permissions,
        }
        for t in registry.list_tools()
    ]


@router.get("/{tool_id}/schema")
async def get_tool_schema(tool_id: str) -> dict[str, Any]:
    """Get a tool's function calling schema."""
    registry = get_tool_registry()
    registry.load_builtin_plugins()
    try:
        plugin = registry.get(tool_id)
    except ToolNotFoundError:
        raise HTTPException(404, f"Tool not found: {tool_id}")
    return plugin.to_function_schema()
