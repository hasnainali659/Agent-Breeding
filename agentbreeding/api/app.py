"""FastAPI Application — the agentbreeding REST API server.

Run with: uvicorn agentbreeding.api.app:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agentbreeding.api.middleware import RateLimitMiddleware, RequestLoggingMiddleware
from agentbreeding.api.routes.agents import router as agents_router
from agentbreeding.api.routes.breeding import router as breeding_router
from agentbreeding.api.routes.evaluation import router as evaluation_router
from agentbreeding.api.routes.evolution import router as evolution_router
from agentbreeding.api.routes.knowledge import router as knowledge_router
from agentbreeding.api.routes.marketplace import router as marketplace_router
from agentbreeding.api.routes.tools import router as tools_router
from agentbreeding.core.database import Database
from agentbreeding.version import __version__


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup and shutdown."""
    # Startup
    Database.connect()
    await Database.ensure_indexes()
    yield
    # Shutdown
    await Database.close()


app = FastAPI(
    title="agentbreeding API",
    description="The AI Agent Breeding Platform — Create, Breed & Evolve AI Agents.",
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── Middleware ─────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware, requests_per_minute=120)
app.add_middleware(RequestLoggingMiddleware)

# ─── Routes ────────────────────────────────────────────────────────────

app.include_router(agents_router, prefix="/v1")
app.include_router(breeding_router, prefix="/v1")
app.include_router(evaluation_router, prefix="/v1")
app.include_router(evolution_router, prefix="/v1")
app.include_router(tools_router, prefix="/v1")
app.include_router(knowledge_router, prefix="/v1")
app.include_router(marketplace_router, prefix="/v1")


@app.get("/", tags=["Health"])
async def root() -> dict[str, str]:
    """API health check."""
    return {
        "name": "agentbreeding",
        "version": __version__,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health() -> dict[str, str]:
    """Detailed health check."""
    return {"status": "healthy", "version": __version__}
