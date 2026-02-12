"""Marketplace Reviews — rating and review system for agents."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agentbreeding.core.database import Database


class ReviewSystem:
    """Rating and review system for marketplace agents."""

    def __init__(self) -> None:
        self._collection = Database.get_db().marketplace_reviews

    async def add_review(
        self,
        listing_id: str,
        user_id: str,
        rating: int,
        comment: str = "",
        org_id: str | None = None,
    ) -> dict[str, Any]:
        """Add a review for a marketplace listing."""
        if not 1 <= rating <= 5:
            raise ValueError("Rating must be between 1 and 5")

        review = {
            "listing_id": listing_id,
            "user_id": user_id,
            "org_id": org_id,
            "rating": rating,
            "comment": comment,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        result = await self._collection.insert_one(review)

        # Update average rating on listing
        await self._update_listing_rating(listing_id)

        return {"review_id": str(result.inserted_id), "status": "created"}

    async def get_reviews(self, listing_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Get reviews for a listing."""
        cursor = (
            self._collection.find({"listing_id": listing_id})
            .sort("created_at", -1)
            .limit(limit)
        )
        reviews: list[dict[str, Any]] = []
        async for doc in cursor:
            doc["_id"] = str(doc["_id"])
            reviews.append(doc)
        return reviews

    async def _update_listing_rating(self, listing_id: str) -> None:
        """Recalculate average rating for a listing."""
        pipeline = [
            {"$match": {"listing_id": listing_id}},
            {"$group": {"_id": None, "avg": {"$avg": "$rating"}, "count": {"$sum": 1}}},
        ]
        cursor = self._collection.aggregate(pipeline)
        async for result in cursor:
            listings = Database.get_db().marketplace_listings
            await listings.update_one(
                {"_id": listing_id},
                {"$set": {
                    "reviews.avg_rating": round(result["avg"], 1),
                    "reviews.count": result["count"],
                }},
            )
