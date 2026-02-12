"""API Middleware — rate limiting, logging, CORS."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.api")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory rate limiter per API key."""

    def __init__(self, app: Any, requests_per_minute: int = 60):
        super().__init__(app)
        self.rpm = requests_per_minute
        self._counters: dict[str, list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        api_key = request.headers.get("X-API-Key", "anonymous")
        now = time.time()

        # Clean old entries
        window = [t for t in self._counters[api_key] if now - t < 60]
        self._counters[api_key] = window

        if len(window) >= self.rpm:
            return Response(
                content='{"detail": "Rate limit exceeded. Max {rpm} requests/minute."}',
                status_code=429,
                media_type="application/json",
            )

        self._counters[api_key].append(now)
        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs request method, path, status, and latency."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        start = time.monotonic()
        response = await call_next(request)
        latency_ms = int((time.monotonic() - start) * 1000)

        logger.info(
            f"{request.method} {request.url.path} → {response.status_code} ({latency_ms}ms)"
        )
        return response
