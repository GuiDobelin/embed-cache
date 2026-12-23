"""SQLite storage for embedding vectors, keyed by model name and text hash."""

from __future__ import annotations

import array
import hashlib
import math
import os
import sqlite3
import sys
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Dtype = Literal["float32", "float64"]

_TYPECODES: dict[str, str] = {"float32": "f", "float64": "d"}
_SCHEMA_VERSION = "1"
_BUSY_TIMEOUT_MS = 30_000
# A rowid table, not WITHOUT ROWID: vector blobs are often larger than a page, and SQLite
# recommends WITHOUT ROWID only for small rows.
# SQLite's default limit on bound parameters is 999 in older builds; stay well below it.
_CHUNK = 400

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    text_hash BLOB NOT NULL,
    dim INTEGER NOT NULL,
    dtype TEXT NOT NULL,
    vector BLOB NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (model, text_hash)
);
"""


@dataclass(frozen=True)
class ModelStats:
    """Number of cached vectors, their dimension and stored size for one model."""

    model: str
    count: int
    dim: int
    bytes: int


def text_hash(text: str) -> bytes:
    """Return the SHA-256 digest used as the cache key for ``text``.

    Lone surrogates (which can appear in text decoded with ``errors="surrogateescape"``) are
    hashed as-is instead of raising.
    """
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()


def _encode(vector: Sequence[float], dtype: Dtype) -> bytes:
    try:
        values = array.array(_TYPECODES[dtype], vector)
    except OverflowError as exc:
        raise ValueError(f"embedding value out of range for {dtype}") from exc
    except TypeError as exc:
        raise TypeError("an embedding must be a sequence of numbers") from exc
    if not values:
        raise ValueError("an embedding must have at least one value")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("an embedding must not contain NaN or infinite values")
    # Store little-endian so a cache file can be copied between machines.
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def _decode(blob: bytes, dtype: str) -> list[float]:
    values = array.array(_TYPECODES[dtype])
    values.frombytes(blob)
    if sys.byteorder == "big":
        values.byteswap()
    return values.tolist()


class EmbeddingCache:
    """A persistent store of embedding vectors in a single SQLite file.

    Vectors are namespaced by ``model``: the same text embedded by two models (or by one model
    with different settings) is stored twice. Every vector of a model must have the same
    dimension, which catches a model being swapped while keeping its name.

    The cache is safe to share between threads, and several processes can use the same file
    (it uses SQLite's WAL journal). Pass ``":memory:"`` for a throwaway in-memory cache.
    """

    def __init__(self, path: str | os.PathLike[str], *, dtype: Dtype = "float32") -> None:
        if dtype not in _TYPECODES:
            raise ValueError(f"dtype must be 'float32' or 'float64', not {dtype!r}")
        self.path = os.fspath(path)
        self.dtype: Dtype = dtype
        self._lock = threading.Lock()
        if self.path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
        try:
            self._conn = sqlite3.connect(
                self.path, check_same_thread=False, timeout=_BUSY_TIMEOUT_MS / 1000
            )
        except sqlite3.OperationalError as exc:
            raise sqlite3.OperationalError(f"{self.path}: {exc}") from exc
        try:
            self._setup()
        except sqlite3.DatabaseError as exc:
            self._conn.close()
            raise type(exc)(f"{self.path}: {exc}") from exc
        except BaseException:
            self._conn.close()
            raise

    def _setup(self) -> None:
        conn = self._conn
        if self.path != ":memory:":
            conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (_SCHEMA_VERSION,),
            )
        (version,) = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if version != _SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path}: cache schema version {version} is not supported "
                f"(this version of embed-cache reads version {_SCHEMA_VERSION})"
            )

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"EmbeddingCache({self.path!r}, dtype={self.dtype!r})"

    def close(self) -> None:
        """Close the database connection. The cache can't be used afterwards."""
        with self._lock:
            self._conn.close()

    def get_many(self, model: str, texts: Sequence[str]) -> list[list[float] | None]:
        """Return the cached vector of each text, or ``None`` where there is none."""
        _check_model(model)
        for text in texts:
            _check_text(text)
        hashes = [text_hash(t) for t in texts]
        found: dict[bytes, list[float]] = {}
        with self._lock:
            for start in range(0, len(hashes), _CHUNK):
                chunk = list(dict.fromkeys(hashes[start : start + _CHUNK]))
                marks = ",".join("?" * len(chunk))
                rows = self._conn.execute(
                    "SELECT text_hash, dtype, vector FROM embeddings "
                    f"WHERE model = ? AND text_hash IN ({marks})",
                    [model, *chunk],
                )
                for digest, dtype, blob in rows:
                    found[digest] = _decode(blob, dtype)
        # Each caller gets its own list, so mutating one result can't affect another.
        return [list(found[h]) if h in found else None for h in hashes]

    def get(self, model: str, text: str) -> list[float] | None:
        """Return the cached vector of ``text``, or ``None``."""
        return self.get_many(model, [text])[0]

    def put_many(
        self, model: str, items: Iterable[tuple[str, Sequence[float]]]
    ) -> list[list[float]]:
        """Store ``(text, vector)`` pairs, replacing any existing vector for the same text.

        All vectors are validated before anything is written, so a bad vector leaves the cache
        unchanged. Returns the vectors as stored (rounded to the cache's ``dtype``), in order.
        """
        _check_model(model)
        now = time.time()
        rows = []
        dims = set()
        for text, vector in items:
            _check_text(text)
            blob = _encode(vector, self.dtype)
            dim = len(blob) // array.array(_TYPECODES[self.dtype]).itemsize
            dims.add(dim)
            rows.append((model, text_hash(text), dim, self.dtype, blob, now))
        if not rows:
            return []
        with self._lock:
            expected = self._model_dim(model)
            if expected is not None:
                dims.add(expected)
            if len(dims) > 1:
                raise ValueError(
                    f"embeddings for model {model!r} must all have the same dimension, "
                    f"got {sorted(dims)}; use a different model name for a different model"
                )
            with self._conn:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO embeddings "
                    "(model, text_hash, dim, dtype, vector, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
        return [_decode(row[4], self.dtype) for row in rows]

    def put(self, model: str, text: str, vector: Sequence[float]) -> list[float]:
        """Store one vector and return it as stored."""
        return self.put_many(model, [(text, vector)])[0]

    def _model_dim(self, model: str) -> int | None:
        # Caller holds the lock. Always read from the database (an indexed lookup): another
        # process may have cleared the model and refilled it with another dimension.
        row = self._conn.execute(
            "SELECT dim FROM embeddings WHERE model = ? LIMIT 1", (model,)
        ).fetchone()
        return None if row is None else row[0]

    def models(self) -> list[ModelStats]:
        """Return per-model statistics, sorted by model name."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT model, COUNT(*), MAX(dim), SUM(LENGTH(vector)) FROM embeddings "
                "GROUP BY model ORDER BY model"
            ).fetchall()
        return [ModelStats(model, count, dim, size) for model, count, dim, size in rows]

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return count

    def delete(self, *, model: str | None = None, older_than: float | None = None) -> int:
        """Delete vectors and return how many were removed.

        ``model`` limits deletion to one model; ``older_than`` (seconds) to vectors stored more
        than that long ago. With neither, everything is deleted.
        """
        if model is not None:
            _check_model(model)
        if older_than is not None and not (older_than >= 0 and math.isfinite(older_than)):
            raise ValueError("older_than must be a non-negative number of seconds")
        where, params = [], []
        if model is not None:
            where.append("model = ?")
            params.append(model)
        if older_than is not None:
            where.append("created_at < ?")
            params.append(time.time() - older_than)
        sql = "DELETE FROM embeddings"
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._lock, self._conn:
            removed = self._conn.execute(sql, params).rowcount
        return removed

    def vacuum(self) -> bool:
        """Rebuild the database file so space freed by :meth:`delete` is returned to the disk.

        Returns ``False`` if another connection kept the WAL file from being truncated; the
        space is then released at a later checkpoint, e.g. the next ``vacuum()``.
        """
        with self._lock:
            if self.path == ":memory:":
                self._conn.execute("VACUUM")
                return True
            self._conn.execute("VACUUM")
            # In WAL mode the rebuilt pages sit in the -wal file until a checkpoint copies them
            # back; truncate it so the space is actually released now. SQLite reports a blocked
            # checkpoint through its result row rather than an error.
            # A TRUNCATE checkpoint waits for readers through the busy handler; don't make the
            # caller wait the full 30 s connection timeout for an idle reader to go away.
            self._conn.execute("PRAGMA busy_timeout = 1000")
            try:
                (busy, _, _) = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            finally:
                self._conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        return busy == 0

    def disk_usage(self) -> int:
        """Return the bytes the cache uses on disk, with its -wal and -shm files (0 in memory)."""
        if self.path == ":memory:":
            return 0
        paths = (self.path, self.path + "-wal", self.path + "-shm")
        return sum(os.path.getsize(p) for p in paths if os.path.exists(p))


def _check_text(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError(f"texts must be str, not {type(text).__name__}")


def _check_model(model: str) -> None:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
