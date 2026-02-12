"""Embedding utilities — generate text embeddings for vector search.

Supports LiteLLM-based embeddings (OpenAI, Cohere, etc.) with a
lightweight fallback using simple TF-IDF-like hashing for offline use.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any


async def embed_text(
    text: str,
    model: str = "text-embedding-3-small",
) -> list[float]:
    """Generate an embedding vector for text using LiteLLM.

    Args:
        text: Text to embed.
        model: Embedding model name (OpenAI, Cohere, etc.).

    Returns:
        Embedding vector as list of floats.
    """
    try:
        from litellm import aembedding

        response = await aembedding(model=model, input=[text])
        return response.data[0]["embedding"]
    except Exception:
        # Fallback to simple hash-based embedding
        return _fallback_embed(text)


async def embed_texts(
    texts: list[str],
    model: str = "text-embedding-3-small",
) -> list[list[float]]:
    """Generate embeddings for multiple texts in batch."""
    try:
        from litellm import aembedding

        response = await aembedding(model=model, input=texts)
        return [d["embedding"] for d in response.data]
    except Exception:
        return [_fallback_embed(t) for t in texts]


def _fallback_embed(text: str, dim: int = 256) -> list[float]:
    """Simple deterministic hash-based embedding for offline/testing use.

    Not suitable for production semantic search — use a real embedding model.
    """
    tokens = text.lower().split()
    vector = [0.0] * dim

    for i, token in enumerate(tokens):
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        for j in range(dim):
            bit = (h >> (j % 128)) & 1
            vector[j] += (1.0 if bit else -1.0) / max(len(tokens), 1)

    # Normalize to unit vector
    magnitude = math.sqrt(sum(v * v for v in vector))
    if magnitude > 0:
        vector = [v / magnitude for v in vector]

    return vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)
