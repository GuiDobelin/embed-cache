"""Re-index a folder of documents twice and show that only changed chunks are embedded.

The embedding function here is a stand-in that sleeps per text, like a remote API would; swap
in fastembed, OpenAI, Voyage or your own model. Run with:

    python examples/reindex.py
"""

from __future__ import annotations

import hashlib
import tempfile
import time
from pathlib import Path

from embed_cache import CachedEmbedder

DOCS = {
    "billing.md": "Invoices are sent on the 1st.\n\nRefunds take 5 business days.",
    "security.md": "Passwords need 12 characters.\n\nSessions expire after 30 minutes.",
    "support.md": "Support is open 9-18 CET.\n\nUrgent issues: use the status page.",
}


def slow_embed(texts: list[str]) -> list[list[float]]:
    """Pretend to call an embedding API: 20 ms per text, 8-dimensional vectors."""
    time.sleep(0.02 * len(texts))
    return [[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]


def chunks(folder: Path) -> list[str]:
    return [p for f in sorted(folder.glob("*.md")) for p in f.read_text().split("\n\n")]


def index(embedder: CachedEmbedder, folder: Path, label: str) -> None:
    before = embedder.info.misses
    texts = chunks(folder)
    embedder.embed(texts)
    print(f"{label + ':':<12}{len(texts)} chunks, {embedder.info.misses - before} embedded")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp, "docs")
        folder.mkdir()
        for name, text in DOCS.items():
            (folder / name).write_text(text)

        with CachedEmbedder(slow_embed, Path(tmp, "cache.sqlite"), model="demo-8d") as embedder:
            index(embedder, folder, "first run")
            index(embedder, folder, "second run")
            (folder / "billing.md").write_text(
                "Invoices are sent on the 1st.\n\nRefunds take 3 business days."
            )
            index(embedder, folder, "after edit")
            info = embedder.info
            print(f"total: {info.hits} hits, {info.misses} misses, {info.calls} API calls")


if __name__ == "__main__":
    main()
