# embed-cache

**Disk cache for text embeddings: wrap any embedding function with a SQLite cache keyed by model and text, so re-indexing and eval runs only embed what changed**

[![CI](https://github.com/GuiDobelin/embed-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/GuiDobelin/embed-cache/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Most RAG pipelines embed the same text again and again: every re-index after editing one
document, every retrieval-eval run after changing a prompt, every notebook restart. With a paid
API that costs money; with a local model it costs minutes. `embed-cache` wraps the embedding
function you already have and stores each vector in one SQLite file, keyed by model name and a
SHA-256 of the text. Later runs embed only the texts the cache hasn't seen yet.

- **Works with any embedder.** Wrap any `f(list[str]) -> vectors` (lists, tuples or NumPy
  arrays): fastembed, sentence-transformers, OpenAI, Voyage or your own model.
- **No dependencies.** Standard library only (`sqlite3`, `array`, `hashlib`).
- **Safe by default.** Vectors are namespaced per model, a dimension change under the same
  model name is rejected, NaN/inf vectors are never cached, and a failed run keeps every batch
  it already finished.
- **Easy to share.** Threads and processes can share one file (WAL journal). Blobs are stored
  little-endian, so you can copy the file between machines or keep it as a CI cache artifact.

```text
$ python examples/reindex.py
first run:  6 chunks, 6 embedded
second run: 6 chunks, 0 embedded
after edit: 6 chunks, 1 embedded
total: 11 hits, 7 misses, 2 API calls
```

## Install

```bash
pip install "git+https://github.com/GuiDobelin/embed-cache"
```

## Usage

### Python

```python
from embed_cache import CachedEmbedder
from fastembed import TextEmbedding

model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

with CachedEmbedder(
    lambda texts: list(model.embed(texts)),
    ".cache/embeddings.sqlite",  # parent folders are created
    model="bge-small-en-v1.5",  # cache namespace, see below
    batch_size=256,  # write to disk after every 256 new texts
) as embed:
    vectors = embed(["What is RAG?", "Retrieval-augmented generation is..."])
    query = embed.embed_one("How do I cite sources?")
    print(embed.info)  # CacheInfo(hits=0, misses=3, calls=2)
```

`embed(texts)` returns one `list[float]` per text, in input order. Duplicate texts in a call are
embedded once. Use `np.asarray(vectors, dtype=np.float32)` if you need an array.

**Choosing `model`.** The cache can't tell whether two embedders produce the same vectors, so
`model` should name everything that changes them: the model id and version, the output
dimension, and any query/document prefix or `input_type`. For example `"text-embedding-3-small@512"`,
`"voyage-3.5@document"` and `"voyage-3.5@query"` are three separate namespaces. If a model
returns a different dimension under a name that already has vectors, `embed-cache` raises a
`ValueError` and doesn't mix them.

Other providers work the same way:

```python
from openai import OpenAI

client = OpenAI()


def openai_embed(texts):
    response = client.embeddings.create(model="text-embedding-3-small", input=texts)
    return [item.embedding for item in response.data]


embed = CachedEmbedder(openai_embed, "cache.sqlite", model="text-embedding-3-small", batch_size=512)
```

```python
import voyageai

vo = voyageai.Client()
docs = CachedEmbedder(
    lambda texts: vo.embed(texts, model="voyage-3.5", input_type="document").embeddings,
    "cache.sqlite",
    model="voyage-3.5@document",
    batch_size=128,
)
```

### Precision

Vectors are stored as `float32` by default. That's how most models produce them, and it takes
half the space of `float64`. Values returned for fresh texts are rounded the same way, so a
vector is identical whether it was just computed or read back from the cache. Pass
`EmbeddingCache(path, dtype="float64")` to keep full double precision.

### Low-level store

`EmbeddingCache` is the storage underneath, if you want to manage vectors yourself:

```python
from embed_cache import EmbeddingCache

with EmbeddingCache("cache.sqlite") as cache:
    cache.put("my-model", "hello", [0.1, 0.2, 0.3])
    cache.get_many("my-model", ["hello", "unseen"])  # [[0.1..., 0.2..., 0.3...], None]
    cache.models()  # [ModelStats(model='my-model', count=1, dim=3, bytes=12)]
    cache.delete(model="old-model")  # or older_than=30 * 86400, or neither for all
    cache.vacuum()  # give freed space back to the disk
```

### CLI

```text
$ embed-cache stats .cache/embeddings.sqlite
MODEL                VECTORS   DIM     SIZE
bge-small-en-v1.5       1200   384  1.8 MiB
voyage-3.5@document      300  1024  1.2 MiB

1500 vectors, 3.8 MiB on disk

$ embed-cache clear .cache/embeddings.sqlite --model voyage-3.5@document
removed 300 vectors

$ embed-cache stats .cache/embeddings.sqlite
MODEL              VECTORS  DIM     SIZE
bge-small-en-v1.5     1200  384  1.8 MiB

1200 vectors, 2.4 MiB on disk
```

`stats --json` prints the same data as JSON. `clear` takes `--model NAME`, `--older-than AGE`
(`45s`, `90m`, `12h`, `30d`, `2w`) or `--all`, and refuses to run without one of them. After
deleting it compacts the file. Neither command creates a cache file that doesn't exist.

### With citerag

citerag's embedders have a `dim` attribute and an `embed(texts) -> np.ndarray` method, so a
cached one is a small adapter. It's useful when you re-ingest a corpus or rerun
`citerag`'s retrieval evaluation:

```python
import numpy as np
from citerag.embeddings import FastEmbedEmbedder
from embed_cache import CachedEmbedder


class CachedCiteragEmbedder:
    def __init__(self, model_name: str, path: str) -> None:
        inner = FastEmbedEmbedder(model_name)
        self.dim = inner.dim
        self._cached = CachedEmbedder(inner.embed, path, model=f"fastembed:{model_name}")

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._cached(texts), dtype=np.float32)
```

## Limitations

- `--older-than` and `delete(older_than=...)` go by when a vector was stored, not when it was
  last read. A pruned vector that's still in use is simply embedded again next time.
- Two processes that miss the same text at the same moment will both embed it. The second write
  replaces the first, with the same vector.
- There's no async API yet. Call `embed` from a worker thread
  (`await asyncio.to_thread(embed, texts)`).

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

## Ecosystem

Part of a set of small tools around [citerag](https://github.com/GuiDobelin/citerag), a self-hostable
RAG API that answers questions about your documents with verifiable citations.

## License

[MIT](LICENSE)
