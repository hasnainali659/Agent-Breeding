"""Tests for the tool plugin system — base, registry, built-in plugins."""

import pytest

from agentbreeding.tools.base import ToolContext, ToolPlugin, ToolResult
from agentbreeding.tools.registry import (
    ToolNotFoundError,
    ToolRateLimitError,
    ToolRegistry,
)
from agentbreeding.tools.builtin.calculator import CalculatorTool
from agentbreeding.tools.builtin.code_executor import CodeExecutorTool
from agentbreeding.tools.builtin.email import EmailTool
from agentbreeding.tools.builtin.webhook import WebhookTool
from agentbreeding.tools.builtin.web_search import WebSearchTool


# ─── ToolResult Tests ──────────────────────────────────────────────────


class TestToolResult:
    def test_success_str(self) -> None:
        r = ToolResult(success=True, data="Hello world")
        assert r.to_str() == "Hello world"

    def test_success_dict(self) -> None:
        r = ToolResult(success=True, data={"key": "value"})
        s = r.to_str()
        assert "key" in s
        assert "value" in s

    def test_error_str(self) -> None:
        r = ToolResult(success=False, error="Something went wrong")
        assert "Error" in r.to_str()
        assert "Something went wrong" in r.to_str()


# ─── ToolContext Tests ─────────────────────────────────────────────────


class TestToolContext:
    def test_permission_check(self) -> None:
        ctx = ToolContext(agent_id="a1", permissions=["read", "write"])
        assert ctx.has_permission("read") is True
        assert ctx.has_permission("delete") is False

    def test_default_permissions(self) -> None:
        ctx = ToolContext(agent_id="a1")
        assert ctx.has_permission("read") is True
        assert ctx.has_permission("write") is False


# ─── ToolRegistry Tests ───────────────────────────────────────────────


class TestToolRegistry:
    def test_register_and_get(self) -> None:
        registry = ToolRegistry()
        calc = CalculatorTool()
        registry.register(calc)

        assert registry.has("calculator")
        assert registry.get("calculator") is calc

    def test_not_found(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.get("nonexistent")

    def test_list_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        registry.register(EmailTool())

        tools = registry.list_tools()
        assert len(tools) == 2
        ids = registry.list_ids()
        assert "calculator" in ids
        assert "email" in ids

    def test_unregister(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())
        assert registry.has("calculator")

        registry.unregister("calculator")
        assert not registry.has("calculator")

    def test_load_builtin(self) -> None:
        registry = ToolRegistry()
        registry.load_builtin_plugins()

        assert registry.has("calculator")
        assert registry.has("email")
        assert registry.has("webhook")
        assert registry.has("web_search")
        assert registry.has("code_executor")
        assert len(registry.list_tools()) == 5

    def test_function_schemas(self) -> None:
        registry = ToolRegistry()
        registry.load_builtin_plugins()

        schemas = registry.get_function_schemas()
        assert len(schemas) == 5
        for s in schemas:
            assert s["type"] == "function"
            assert "name" in s["function"]
            assert "parameters" in s["function"]

    def test_function_schemas_filtered(self) -> None:
        registry = ToolRegistry()
        registry.load_builtin_plugins()

        schemas = registry.get_function_schemas(["calculator", "email"])
        assert len(schemas) == 2

    @pytest.mark.asyncio
    async def test_rate_limit(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())

        ctx = ToolContext(agent_id="test", rate_limit=2)

        # First two calls succeed
        await registry.execute("calculator", {"expression": "1+1"}, ctx)
        await registry.execute("calculator", {"expression": "2+2"}, ctx)

        # Third call hits rate limit
        with pytest.raises(ToolRateLimitError):
            await registry.execute("calculator", {"expression": "3+3"}, ctx)

    @pytest.mark.asyncio
    async def test_rate_limit_reset(self) -> None:
        registry = ToolRegistry()
        registry.register(CalculatorTool())

        ctx = ToolContext(agent_id="test", rate_limit=1)
        await registry.execute("calculator", {"expression": "1+1"}, ctx)

        registry.reset_rate_limits()
        # Should work again after reset
        result = await registry.execute("calculator", {"expression": "2+2"}, ctx)
        assert result.success


# ─── Calculator Plugin Tests ──────────────────────────────────────────


class TestCalculatorTool:
    @pytest.mark.asyncio
    async def test_basic_arithmetic(self) -> None:
        calc = CalculatorTool()
        result = await calc.execute({"expression": "2 + 3 * 4"})
        assert result.success
        assert result.data["result"] == 14.0

    @pytest.mark.asyncio
    async def test_percentage(self) -> None:
        calc = CalculatorTool()
        result = await calc.execute({
            "expression": "25",
            "operation": "percentage",
            "values": {"value": 25, "total": 200},
        })
        assert result.success
        assert result.data["percentage"] == 12.5

    @pytest.mark.asyncio
    async def test_discount(self) -> None:
        calc = CalculatorTool()
        result = await calc.execute({
            "expression": "20",
            "operation": "discount",
            "values": {"price": 100, "discount": 20},
        })
        assert result.success
        assert result.data["final_price"] == 80.0
        assert result.data["savings"] == 20.0

    @pytest.mark.asyncio
    async def test_safe_eval_blocks_imports(self) -> None:
        calc = CalculatorTool()
        result = await calc.execute({"expression": "__import__('os').system('echo hi')"})
        assert not result.success

    @pytest.mark.asyncio
    async def test_math_functions(self) -> None:
        calc = CalculatorTool()
        result = await calc.execute({"expression": "sqrt(16)"})
        assert result.success
        assert result.data["result"] == 4.0


# ─── Email Plugin Tests ──────────────────────────────────────────────


class TestEmailTool:
    @pytest.mark.asyncio
    async def test_draft_email(self) -> None:
        email = EmailTool()
        result = await email.execute({
            "action": "draft",
            "to": "customer@example.com",
            "subject": "Follow up",
            "body": "Hi, just checking in on our conversation.",
        })
        assert result.success
        assert result.data["to"] == "customer@example.com"
        assert result.data["status"] == "drafted"

    @pytest.mark.asyncio
    async def test_missing_fields(self) -> None:
        email = EmailTool()
        result = await email.execute({"action": "draft", "to": "", "subject": "", "body": ""})
        assert not result.success

    def test_schema(self) -> None:
        email = EmailTool()
        schema = email.to_function_schema()
        assert schema["function"]["name"] == "email"
        assert "to" in schema["function"]["parameters"]["properties"]


# ─── Code Executor Plugin Tests ───────────────────────────────────────


class TestCodeExecutorTool:
    @pytest.mark.asyncio
    async def test_basic_code(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": "result = 2 + 2"})
        assert result.success
        assert result.data["result"] == 4

    @pytest.mark.asyncio
    async def test_print_output(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": "print('hello world')"})
        assert result.success
        assert "hello world" in result.data["stdout"]

    @pytest.mark.asyncio
    async def test_blocks_os_import(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": "import os\nos.listdir('.')"})
        assert not result.success
        assert "Forbidden" in result.error

    @pytest.mark.asyncio
    async def test_blocks_subprocess(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": "import subprocess\nsubprocess.run(['ls'])"})
        assert not result.success

    @pytest.mark.asyncio
    async def test_math_allowed(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": "result = math.sqrt(144)"})
        assert result.success
        assert result.data["result"] == 12.0

    @pytest.mark.asyncio
    async def test_empty_code(self) -> None:
        executor = CodeExecutorTool()
        result = await executor.execute({"code": ""})
        assert not result.success


# ─── Webhook Plugin Tests ─────────────────────────────────────────────


class TestWebhookTool:
    def test_schema(self) -> None:
        wh = WebhookTool()
        schema = wh.to_function_schema()
        assert schema["function"]["name"] == "webhook"
        assert "url" in schema["function"]["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_missing_url(self) -> None:
        wh = WebhookTool()
        result = await wh.execute({"url": ""})
        assert not result.success
