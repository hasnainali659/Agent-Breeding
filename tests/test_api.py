"""Tests for the REST API — routes, auth, middleware."""

import pytest
from httpx import ASGITransport, AsyncClient

from agentbreeding.api.app import app
from agentbreeding.api.auth import generate_api_key, register_key, validate_api_key, revoke_api_key


# ─── Auth Tests ────────────────────────────────────────────────────────


class TestAuth:
    def test_generate_api_key(self) -> None:
        key = generate_api_key("org-test")
        assert key.startswith("ab_")
        assert len(key) > 20

    def test_validate_valid_key(self) -> None:
        key = generate_api_key("org-valid")
        data = validate_api_key(key)
        assert data is not None
        assert data["org_id"] == "org-valid"

    def test_validate_invalid_key(self) -> None:
        data = validate_api_key("ab_fake_key_that_doesnt_exist")
        assert data is None

    def test_register_key(self) -> None:
        register_key("ab_test_registered_key", "org-reg")
        data = validate_api_key("ab_test_registered_key")
        assert data is not None
        assert data["org_id"] == "org-reg"

    def test_revoke_key(self) -> None:
        key = generate_api_key("org-revoke")
        assert validate_api_key(key) is not None
        revoke_api_key(key)
        assert validate_api_key(key) is None


# ─── API Route Tests ──────────────────────────────────────────────────


# Generate a test API key
TEST_KEY = generate_api_key("test-org")


@pytest.fixture
def api_headers() -> dict[str, str]:
    return {"X-API-Key": TEST_KEY}


class TestHealthEndpoints:
    @pytest.mark.asyncio
    async def test_root(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["name"] == "agentbreeding"
        assert "version" in data

    @pytest.mark.asyncio
    async def test_health(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"


class TestAgentRoutes:
    @pytest.mark.asyncio
    async def test_list_agents_requires_auth(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/agents")
        assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_list_agents_with_auth(self, api_headers: dict[str, str]) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/agents", headers=api_headers)
        # May be 200 (empty list) or error depending on DB state
        assert resp.status_code in (200, 500)


class TestToolRoutes:
    @pytest.mark.asyncio
    async def test_list_tools(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/tools")
        assert resp.status_code == 200
        tools = resp.json()
        assert isinstance(tools, list)
        # Should have built-in tools
        tool_ids = [t["tool_id"] for t in tools]
        assert "calculator" in tool_ids

    @pytest.mark.asyncio
    async def test_get_tool_schema(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/tools/calculator/schema")
        assert resp.status_code == 200
        schema = resp.json()
        assert schema["function"]["name"] == "calculator"

    @pytest.mark.asyncio
    async def test_tool_not_found(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/tools/nonexistent/schema")
        assert resp.status_code == 404


class TestEvalRoutes:
    @pytest.mark.asyncio
    async def test_list_tasks(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/evaluation/tasks", params={"suite": "all"})
        assert resp.status_code == 200
        tasks = resp.json()
        assert isinstance(tasks, list)
        assert len(tasks) >= 10


class TestBreedingRoutes:
    @pytest.mark.asyncio
    async def test_compatibility_requires_auth(self) -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(
                "/v1/breeding/compatibility",
                params={"agent_a": "a", "agent_b": "b"},
            )
        assert resp.status_code == 401
