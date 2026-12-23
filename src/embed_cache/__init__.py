"""Disk cache for text embeddings: wrap any embedding function with a SQLite cache keyed by model
and text, so re-indexing and eval runs only embed what changed."""

__version__ = "0.1.0"
