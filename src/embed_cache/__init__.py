"""Disk cache for text embeddings: wrap any embedding function with a SQLite cache keyed by model
and text, so re-indexing and eval runs only embed what changed."""

from embed_cache.cached import CachedEmbedder, CacheInfo, EmbedFn
from embed_cache.store import EmbeddingCache, ModelStats, text_hash

__version__ = "0.1.0"

__all__ = [
    "CacheInfo",
    "CachedEmbedder",
    "EmbedFn",
    "EmbeddingCache",
    "ModelStats",
    "__version__",
    "text_hash",
]
