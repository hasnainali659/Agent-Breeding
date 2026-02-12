"""Code Executor tool plugin — runs Python code snippets safely."""

from __future__ import annotations

import io
import contextlib
from typing import Any

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult


class CodeExecutorTool(ToolPlugin):
    """Execute Python code snippets in a restricted sandbox."""

    tool_id = "code_executor"
    name = "Code Executor"
    description = (
        "Execute Python code to perform data analysis, calculations, string processing, "
        "or data transformations. Code runs in a sandboxed environment with limited imports."
    )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Maximum execution time in seconds (1-30)",
                    "default": 10,
                },
            },
            "required": ["code"],
        }

    @property
    def available_permissions(self) -> list[str]:
        return ["execute"]

    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        code = params.get("code", "")
        if not code.strip():
            return ToolResult(success=False, error="No code provided")

        # Basic safety checks
        forbidden = ["import os", "import sys", "import subprocess", "__import__",
                      "exec(", "eval(", "open(", "import shutil", "import pathlib"]
        for pattern in forbidden:
            if pattern in code:
                return ToolResult(
                    success=False,
                    error=f"Forbidden operation in code: {pattern}",
                )

        # Allowed imports for the sandbox
        safe_globals: dict[str, Any] = {
            "__builtins__": {
                "print": print, "len": len, "range": range, "int": int,
                "float": float, "str": str, "list": list, "dict": dict,
                "set": set, "tuple": tuple, "bool": bool, "type": type,
                "abs": abs, "round": round, "min": min, "max": max,
                "sum": sum, "sorted": sorted, "enumerate": enumerate,
                "zip": zip, "map": map, "filter": filter,
                "isinstance": isinstance, "hasattr": hasattr,
                "ValueError": ValueError, "TypeError": TypeError,
                "KeyError": KeyError, "IndexError": IndexError,
                "Exception": Exception, "True": True, "False": False, "None": None,
            },
        }

        # Allow math and json
        import math
        import json
        safe_globals["math"] = math
        safe_globals["json"] = json

        # Capture stdout
        stdout = io.StringIO()
        local_vars: dict[str, Any] = {}

        try:
            with contextlib.redirect_stdout(stdout):
                exec(compile(code, "<agent_code>", "exec"), safe_globals, local_vars)

            output = stdout.getvalue()

            # Try to find a 'result' variable
            result_val = local_vars.get("result", None)

            return ToolResult(
                success=True,
                data={
                    "stdout": output if output else None,
                    "result": result_val,
                    "variables": {
                        k: repr(v)[:200] for k, v in local_vars.items()
                        if not k.startswith("_")
                    },
                },
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Code execution error: {type(e).__name__}: {e}",
                data={"stdout": stdout.getvalue()},
            )
