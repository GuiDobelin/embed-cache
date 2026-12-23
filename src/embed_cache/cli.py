import argparse
import json
import os
import re
import sqlite3
import sys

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
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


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
    # Never create a cache file as a side effect of inspecting one.
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no cache file at {path}")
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
    rows += [(m.model, str(m.count), str(m.dim), format_bytes(m.bytes)) for m in models]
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
        if removed:
            cache.vacuum()
    print(f"removed {removed} vector{'s' if removed != 1 else ''}")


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
