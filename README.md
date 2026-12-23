# embed-cache

**Disk cache for text embeddings: wrap any embedding function with a SQLite cache keyed by model and text, so re-indexing and eval runs only embed what changed**

[![CI](https://github.com/GuiDobelin/embed-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/GuiDobelin/embed-cache/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<!-- TODO: one paragraph on the problem this solves and who it is for. -->

```text
$ embed-cache --help
```

## Install

```bash
pip install "git+https://github.com/GuiDobelin/embed-cache"
```

## Usage

### CLI

```bash
embed-cache ...
```

### Python

```python
import embed_cache
```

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
