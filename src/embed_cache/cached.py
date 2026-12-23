"""Wrap an embedding function so it only computes vectors that aren't cached yet."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from embed_cache.store import EmbeddingCache, round_trip

EmbedFn = Callable[[list[str]], Sequence[Sequence[float]]]


@dataclass
class CacheInfo:
    """Counters for one :class:`CachedEmbedder`.

    ``hits`` and ``misses`` count distinct texts per call: a text repeated within one call is
    looked up and embedded once. ``calls`` counts calls to the wrapped embedding function.
    """

    hits: int = 0
    misses: int = 0
    calls: int = 0


class CachedEmbedder:
    """Call ``embed_fn`` only for texts that aren't in the cache, and remember the results.

    ``embed_fn`` takes a list of strings and returns one vector per string, in order (a list of
    lists, a NumPy array, ...). ``model`` names the cache namespace: include everything that
    changes the vectors, such as the model id, its version, output dimension or a query/passage
    prefix, e.g. ``"text-embedding-3-small@512"``.

    ``cache`` is an :class:`EmbeddingCache` or a path to one. Vectors are returned as lists of
    floats exactly as stored, so a fresh vector and the same vector read back from the cache
    later are identical (with the default ``float32`` storage, fresh values are rounded).

    New vectors are written after each batch of ``batch_size`` texts, so a long run that fails
    halfway keeps the work already done.
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        cache: EmbeddingCache | str | os.PathLike[str],
        *,
        model: str,
        batch_size: int | None = None,
    ) -> None:
        if not callable(embed_fn):
            raise TypeError("embed_fn must be callable")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if batch_size is not None and (isinstance(batch_size, bool) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer or None")
        self.embed_fn = embed_fn
        self._owns_cache = not isinstance(cache, EmbeddingCache)
        self.cache = EmbeddingCache(cache) if self._owns_cache else cache
        self.model = model
        self.batch_size = batch_size
        self.info = CacheInfo()

    def __enter__(self) -> CachedEmbedder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the cache if this embedder opened it from a path."""
        if self._owns_cache:
            self.cache.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in order, embedding only the cache misses."""
        if isinstance(texts, str | bytes):
            raise TypeError("texts must be a sequence of strings, not a single string")
        texts = list(texts)
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"texts must be str, not {type(text).__name__}")
        unique = list(dict.fromkeys(texts))
        cached = self.cache.get_many(self.model, unique)
        vectors = {t: v for t, v in zip(unique, cached, strict=True) if v is not None}
        missing = [t for t in unique if t not in vectors]
        self.info.hits += len(unique) - len(missing)
        self.info.misses += len(missing)

        size = self.batch_size or len(missing) or 1
        for start in range(0, len(missing), size):
            batch = missing[start : start + size]
            fresh = self._call(batch)
            self.cache.put_many(self.model, zip(batch, fresh, strict=True))
            for text, vector in zip(batch, fresh, strict=True):
                vectors[text] = round_trip(vector, self.cache.dtype)

        return [list(vectors[t]) for t in texts]

    __call__ = embed

    def embed_one(self, text: str) -> list[float]:
        """Return the vector of a single text."""
        return self.embed([text])[0]

    def _call(self, batch: list[str]) -> list[Sequence[float]]:
        self.info.calls += 1
        result = self.embed_fn(batch)
        try:
            rows = list(result)
        except TypeError:
            raise TypeError(
                f"embed_fn must return a sequence of vectors, got {type(result).__name__}"
            ) from None
        if len(rows) != len(batch):
            raise ValueError(f"embed_fn returned {len(rows)} vectors for {len(batch)} texts")
        return rows
