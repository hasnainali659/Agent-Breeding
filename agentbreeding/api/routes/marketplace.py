"""Marketplace REST API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from agentbreeding.api.auth import get_current_org

router = APIRouter(prefix="/marketplace", tags=["Marketplace"])


class PublishRequest(BaseModel):
    agent_id: str
    name: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    pricing_type: str = "free"
    price_usd: float = 0.0


class ReviewRequest(BaseModel):
    rating: int
    comment: str = ""


@router.get("/agents")
async def browse_marketplace(
    domain: str | None = None,
    query: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Browse marketplace agents."""
    from agentbreeding.marketplace.listing import MarketplaceListing
    mp = MarketplaceListing()
    return await mp.search(query=query, domain=domain, limit=limit)


@router.get("/agents/{listing_id}")
async def get_listing(listing_id: str) -> dict[str, Any]:
    """Get marketplace listing details."""
    from agentbreeding.marketplace.listing import MarketplaceListing
    mp = MarketplaceListing()
    listing = await mp.get(listing_id)
    if not listing:
        raise HTTPException(404, "Listing not found")
    return listing


@router.post("/publish", status_code=201)
async def publish_agent(
    body: PublishRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Publish an agent to the marketplace."""
    from agentbreeding.marketplace.listing import MarketplaceListing
    mp = MarketplaceListing()
    try:
        return await mp.publish(
            agent_id=body.agent_id,
            name=body.name,
            description=body.description,
            tags=body.tags,
            pricing_type=body.pricing_type,
            price_usd=body.price_usd,
            org_id=org_id,
        )
    except Exception as e:
        raise HTTPException(400, str(e))


@router.post("/agents/{listing_id}/clone", status_code=201)
async def clone_agent(
    listing_id: str,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Clone a marketplace agent into your organization."""
    from agentbreeding.marketplace.clone import MarketplaceCloner
    cloner = MarketplaceCloner()
    try:
        return await cloner.clone(listing_id, org_id)
    except ValueError as e:
        raise HTTPException(404, str(e))


@router.post("/agents/{listing_id}/reviews", status_code=201)
async def add_review(
    listing_id: str,
    body: ReviewRequest,
    org_id: str = Depends(get_current_org),
) -> dict[str, Any]:
    """Add a review for a marketplace agent."""
    from agentbreeding.marketplace.reviews import ReviewSystem
    reviews = ReviewSystem()
    try:
        return await reviews.add_review(listing_id, org_id, body.rating, body.comment, org_id)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/agents/{listing_id}/reviews")
async def get_reviews(listing_id: str, limit: int = 20) -> list[dict[str, Any]]:
    """Get reviews for a marketplace agent."""
    from agentbreeding.marketplace.reviews import ReviewSystem
    reviews = ReviewSystem()
    return await reviews.get_reviews(listing_id, limit)
