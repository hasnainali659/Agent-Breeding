"""Authentication — API key and JWT-based auth for the REST API.

Provides dependency injection for FastAPI routes.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from typing import Any

from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader

from agentbreeding.utils.logger import get_logger

logger = get_logger("agentbreeding.api.auth")

# API key header scheme
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# In-memory key store (production would use database)
_api_keys: dict[str, dict[str, Any]] = {}


def generate_api_key(org_id: str, name: str = "default") -> str:
    """Generate a new API key for an organization."""
    raw_key = f"ab_{secrets.token_urlsafe(32)}"
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    _api_keys[key_hash] = {
        "org_id": org_id,
        "name": name,
        "created_at": time.time(),
        "active": True,
    }
    return raw_key


def register_key(raw_key: str, org_id: str) -> None:
    """Register an existing API key (for testing/bootstrapping)."""
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    _api_keys[key_hash] = {
        "org_id": org_id,
        "name": "registered",
        "created_at": time.time(),
        "active": True,
    }


def validate_api_key(raw_key: str) -> dict[str, Any] | None:
    """Validate an API key and return its metadata."""
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    key_data = _api_keys.get(key_hash)
    if key_data and key_data.get("active"):
        return key_data
    return None


def revoke_api_key(raw_key: str) -> bool:
    """Revoke an API key."""
    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
    if key_hash in _api_keys:
        _api_keys[key_hash]["active"] = False
        return True
    return False


async def get_current_org(api_key: str | None = Security(api_key_header)) -> str:
    """FastAPI dependency — extract org_id from API key.

    Returns org_id if valid, raises 401 if not.
    """
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API key. Set X-API-Key header.")

    key_data = validate_api_key(api_key)
    if not key_data:
        raise HTTPException(status_code=401, detail="Invalid or revoked API key.")

    return key_data["org_id"]


async def get_optional_org(api_key: str | None = Security(api_key_header)) -> str | None:
    """FastAPI dependency — extract org_id if provided, None otherwise."""
    if not api_key:
        return None
    key_data = validate_api_key(api_key)
    return key_data["org_id"] if key_data else None
