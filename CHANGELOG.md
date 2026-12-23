# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-23

### Added

- `CachedEmbedder`: wraps any `f(list[str]) -> vectors` embedding function, embeds only texts
  missing from the cache, deduplicates texts within a call, writes after every `batch_size`
  batch so failed runs keep their progress, and counts hits, misses and calls in `info`.
- `EmbeddingCache`: SQLite store keyed by model name and SHA-256 of the text, with `float32`
  (default) or `float64` little-endian blobs, a per-model dimension check, WAL journal for
  multi-process use, `models()` stats, `delete(model=, older_than=)`, `vacuum()` and
  `disk_usage()`. NaN, infinite and empty vectors are rejected.
- `embed-cache stats` (table or `--json`) and `embed-cache clear` (`--model`, `--older-than`,
  `--all`) commands.
- `examples/reindex.py`: re-indexing a folder twice embeds only the changed chunk.
