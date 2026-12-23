import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import embed_cache
from embed_cache import EmbeddingCache, __version__

_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_age(value: str) -> float:
    """Parse an age such as ``45s``, ``90m``, ``12h``, ``30d`` or ``2w`` into seconds."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*", value)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid age {value!r}: use a number and a unit, e.g. 45s, 90m, 12h, 30d, 2w"
        )
    return float(match[1]) * _UNITS[match[2]]


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB"):
        value /= 1024
        # Compare the rounded value, so 1048575 bytes reads 1.0 MiB and not 1024.0 KiB.
        if round(value, 1) < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
    raise AssertionError("unreachable")


def _printable(name: str) -> str:
    """Escape control characters so a model name can't break the table layout."""
    return re.sub(r"[\x00-\x1f\x7f]", lambda m: repr(m[0])[1:-1], name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="embed-cache",
        description=embed_cache.__doc__,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    stats = commands.add_parser("stats", help="show cached vectors per model")
    stats.add_argument("path", help="cache file")
    stats.add_argument("--json", action="store_true", help="print JSON instead of a table")

    clear = commands.add_parser(
        "clear",
        help="delete cached vectors and shrink the file",
        description="Delete cached "
        "vectors (by model, by age, or all of them), then compact the file.",
    )
    clear.add_argument("path", help="cache file")
    clear.add_argument("--model", help="only delete vectors of this model")
    clear.add_argument(
        "--older-than",
        type=parse_age,
        metavar="AGE",
        help="only delete vectors stored longer ago than AGE (e.g. 30d, 12h)",
    )
    clear.add_argument(
        "--all", action="store_true", help="delete every vector (required without filters)"
    )
    return parser


def _open(path: str) -> EmbeddingCache:
    # Never create a cache file, or add cache tables to some other SQLite database, as a side
    # effect of inspecting one: check read-only first.
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no cache file at {path}")
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"{path} is not an embed-cache file ({exc})") from None
    finally:
        conn.close()
    if not {"meta", "embeddings"} <= tables:
        raise ValueError(f"{path} is not an embed-cache file")
    return EmbeddingCache(path)


def _stats(args: argparse.Namespace) -> None:
    with _open(args.path) as cache:
        models = cache.models()
        disk = cache.disk_usage()
    if args.json:
        data = {
            "path": args.path,
            "disk_bytes": disk,
            "models": [
                {"model": m.model, "vectors": m.count, "dim": m.dim, "vector_bytes": m.bytes}
                for m in models
            ],
        }
        print(json.dumps(data, indent=2))
        return
    if not models:
        print(f"{args.path}: empty")
        return
    rows = [("MODEL", "VECTORS", "DIM", "SIZE")]
    rows += [(_printable(m.model), str(m.count), str(m.dim), format_bytes(m.bytes)) for m in models]
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    for row in rows:
        print(
            "  ".join(
                cell.ljust(w) if i == 0 else cell.rjust(w)
                for i, (cell, w) in enumerate(zip(row, widths, strict=True))
            ).rstrip()
        )
    total = sum(m.count for m in models)
    print(f"\n{total} vectors, {format_bytes(disk)} on disk")


def _clear(args: argparse.Namespace) -> None:
    if args.model is None and args.older_than is None and not args.all:
        raise ValueError("refusing to delete everything: pass --model, --older-than or --all")
    if args.all and (args.model is not None or args.older_than is not None):
        raise ValueError("--all can't be combined with --model or --older-than")
    with _open(args.path) as cache:
        removed = cache.delete(model=args.model, older_than=args.older_than)
        compacted = cache.vacuum() if removed else True
    print(f"removed {removed} vector{'s' if removed != 1 else ''}")
    if not compacted:
        print(
            "note: another process is using the cache, so the file will shrink at a later "
            "checkpoint (run clear or vacuum again when it is idle)",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"stats": _stats, "clear": _clear}
    try:
        handlers[args.command](args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"embed-cache: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
