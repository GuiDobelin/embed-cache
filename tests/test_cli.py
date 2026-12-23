import argparse
import json
import sqlite3

import pytest

import embed_cache
from embed_cache import EmbeddingCache, __version__
from embed_cache.cli import format_bytes, main, parse_age


@pytest.fixture
def filled(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("bge-small", [(str(i), [0.5] * 384) for i in range(3)])
        cache.put("hash-512", "x", [1.0] * 512)
    return db


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_command_is_required(capsys):
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2


def test_help_shows_description(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "embed-cache" in out
    assert embed_cache.__doc__.split()[0] in out


def test_stats_table(filled, capsys):
    assert main(["stats", str(filled)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["MODEL", "VECTORS", "DIM", "SIZE"]
    assert lines[1].split() == ["bge-small", "3", "384", "4.5", "KiB"]
    assert lines[2].split() == ["hash-512", "1", "512", "2.0", "KiB"]
    assert lines[-1].startswith("4 vectors, ") and lines[-1].endswith(" on disk")


def test_stats_json(filled, capsys):
    assert main(["stats", str(filled), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["models"][0] == {
        "model": "bge-small",
        "vectors": 3,
        "dim": 384,
        "vector_bytes": 3 * 384 * 4,
    }
    assert data["disk_bytes"] > 0


def test_stats_empty(db, capsys):
    EmbeddingCache(db).close()
    assert main(["stats", str(db)]) == 0
    assert "empty" in capsys.readouterr().out


def test_missing_file_is_an_error_and_not_created(tmp_path, capsys):
    path = tmp_path / "nope.sqlite"
    assert main(["stats", str(path)]) == 1
    assert "no cache file" in capsys.readouterr().err
    assert not path.exists()


def test_not_a_database_is_an_error(tmp_path, capsys):
    path = tmp_path / "notes.txt"
    path.write_text("hello " * 1000)
    assert main(["stats", str(path)]) == 1
    assert "notes.txt" in capsys.readouterr().err


def test_clear_requires_a_filter(filled, capsys):
    assert main(["clear", str(filled)]) == 1
    assert "--all" in capsys.readouterr().err
    with EmbeddingCache(filled) as cache:
        assert len(cache) == 4


def test_clear_all_cannot_combine(filled, capsys):
    assert main(["clear", str(filled), "--all", "--model", "x"]) == 1


def test_clear_by_model(filled, capsys):
    assert main(["clear", str(filled), "--model", "bge-small"]) == 0
    assert capsys.readouterr().out.strip() == "removed 3 vectors"
    with EmbeddingCache(filled) as cache:
        assert [m.model for m in cache.models()] == ["hash-512"]


def test_clear_older_than_keeps_recent(filled, capsys):
    assert main(["clear", str(filled), "--older-than", "1d"]) == 0
    assert capsys.readouterr().out.strip() == "removed 0 vectors"


def test_clear_all(filled, capsys):
    assert main(["clear", str(filled), "--all"]) == 0
    assert capsys.readouterr().out.strip() == "removed 4 vectors"


@pytest.mark.parametrize(
    "text, seconds",
    [("45s", 45), ("90m", 5400), ("12h", 43200), ("30d", 2592000), ("2w", 1209600), ("1.5h", 5400)],
)
def test_parse_age(text, seconds):
    assert parse_age(text) == seconds


@pytest.mark.parametrize("text", ["30", "d", "-1d", "1y", "", "nan d"])
def test_parse_age_rejects(text):
    with pytest.raises(argparse.ArgumentTypeError):
        parse_age(text)


@pytest.mark.parametrize(
    "size, text",
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1536, "1.5 KiB"),
        (1024**2 - 1, "1.0 MiB"),
        (1024**2 - 60_000, "965.4 KiB"),
        (5 * 1024**3, "5.0 GiB"),
        (5000 * 1024**3, "5000.0 GiB"),
    ],
)
def test_format_bytes(size, text):
    assert format_bytes(size) == text


def test_other_sqlite_database_is_rejected_and_untouched(tmp_path, capsys):
    path = tmp_path / "app.db"
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("CREATE TABLE users (id INTEGER)")
    conn.close()
    before = path.read_bytes()
    assert main(["stats", str(path)]) == 1
    assert main(["clear", str(path), "--all"]) == 1
    assert "not an embed-cache file" in capsys.readouterr().err
    assert path.read_bytes() == before
    assert not (tmp_path / "app.db-wal").exists()


def test_path_with_uri_special_characters(tmp_path, capsys):
    path = tmp_path / "odd ?#% name.sqlite"
    EmbeddingCache(path).close()
    assert main(["stats", str(path)]) == 0


def test_stats_escapes_control_characters(db, capsys):
    with EmbeddingCache(db) as cache:
        cache.put("bad\nname", "x", [1.0])
    assert main(["stats", str(db)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].split()[0] == "bad\\nname"


def test_clear_warns_when_checkpoint_is_blocked(filled, capsys):
    reader = sqlite3.connect(filled)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM embeddings").fetchone()
    try:
        assert main(["clear", str(filled), "--model", "hash-512"]) == 0
    finally:
        reader.close()
    captured = capsys.readouterr()
    assert captured.out.strip() == "removed 1 vector"
    assert "later checkpoint" in captured.err
