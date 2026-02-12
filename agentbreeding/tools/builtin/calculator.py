"""Calculator tool plugin — performs mathematical and financial calculations."""

from __future__ import annotations

import math
from typing import Any

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult


class CalculatorTool(ToolPlugin):
    """Perform mathematical calculations. Supports arithmetic, percentages, and financial math."""

    tool_id = "calculator"
    name = "Calculator"
    description = (
        "Perform mathematical calculations including arithmetic, percentages, "
        "margins, discounts, and basic financial math. Use when you need exact numbers."
    )

    @property
    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate (e.g., '1500 * 0.8', '(100 - 25) / 100')",
                },
                "operation": {
                    "type": "string",
                    "enum": [
                        "evaluate", "percentage", "discount", "margin",
                        "compound_interest", "roi",
                    ],
                    "default": "evaluate",
                },
                "values": {
                    "type": "object",
                    "description": "Named values for specific operations",
                },
            },
            "required": ["expression"],
        }

    async def execute(self, params: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        operation = params.get("operation", "evaluate")
        expression = params.get("expression", "")
        values = params.get("values", {})

        try:
            if operation == "evaluate":
                result = self._safe_eval(expression)
                return ToolResult(success=True, data={"expression": expression, "result": result})

            elif operation == "percentage":
                value = float(values.get("value", expression))
                total = float(values.get("total", 100))
                pct = (value / total) * 100
                return ToolResult(success=True, data={"percentage": round(pct, 2), "value": value, "total": total})

            elif operation == "discount":
                price = float(values.get("price", 0))
                discount_pct = float(values.get("discount", expression))
                final = price * (1 - discount_pct / 100)
                savings = price - final
                return ToolResult(success=True, data={
                    "original": price, "discount": f"{discount_pct}%",
                    "final_price": round(final, 2), "savings": round(savings, 2),
                })

            elif operation == "margin":
                cost = float(values.get("cost", 0))
                price = float(values.get("price", expression))
                margin = ((price - cost) / price) * 100
                return ToolResult(success=True, data={
                    "cost": cost, "price": price, "margin": f"{round(margin, 2)}%",
                })

            elif operation == "roi":
                investment = float(values.get("investment", 0))
                returns = float(values.get("returns", expression))
                roi = ((returns - investment) / investment) * 100
                return ToolResult(success=True, data={
                    "investment": investment, "returns": returns, "roi": f"{round(roi, 2)}%",
                })

            else:
                result = self._safe_eval(expression)
                return ToolResult(success=True, data={"result": result})

        except Exception as e:
            return ToolResult(success=False, error=f"Calculation error: {e}")

    def _safe_eval(self, expression: str) -> float:
        """Safely evaluate a math expression (no code execution)."""
        allowed_names = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sqrt": math.sqrt, "pow": pow, "log": math.log, "log10": math.log10,
            "ceil": math.ceil, "floor": math.floor, "pi": math.pi, "e": math.e,
        }
        # Remove anything that's not math
        sanitized = expression.replace("^", "**")
        code = compile(sanitized, "<calculator>", "eval")

        for name in code.co_names:
            if name not in allowed_names:
                raise ValueError(f"Disallowed name in expression: {name}")

        return float(eval(code, {"__builtins__": {}}, allowed_names))
