import sqlite3
import threading
import time

import pytest

from embed_cache.store import EmbeddingCache, ModelStats, text_hash


def test_put_and_get_round_trip(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "hello", [0.5, -1.0, 2.0])
        assert cache.get("m", "hello") == [0.5, -1.0, 2.0]
        assert cache.get("m", "missing") is None
        assert cache.get("other-model", "hello") is None


def test_persists_across_instances(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "hello", [1.0, 2.0])
    with EmbeddingCache(db) as cache:
        assert cache.get("m", "hello") == [1.0, 2.0]
        assert len(cache) == 1


def test_get_many_keeps_order_and_duplicates(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("m", [("a", [1.0]), ("b", [2.0])])
        assert cache.get_many("m", ["b", "x", "a", "b"]) == [[2.0], None, [1.0], [2.0]]


def test_get_many_results_are_independent(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "a", [1.0])
        first, second = cache.get_many("m", ["a", "a"])
        first.append(99.0)
        assert second == [1.0]


def test_get_many_beyond_sqlite_parameter_limit(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("m", [(str(i), [float(i)]) for i in range(2500)])
        texts = [str(i) for i in range(2600)]
        result = cache.get_many("m", texts)
        assert result[:2500] == [[float(i)] for i in range(2500)]
        assert result[2500:] == [None] * 100


def test_float32_rounds_and_float64_is_exact(db, tmp_path):
    value = 0.1
    with EmbeddingCache(db) as cache:
        cache.put("m", "t", [value])
        assert cache.get("m", "t") != [value]
        assert cache.get("m", "t") == pytest.approx([value], rel=1e-7)
    with EmbeddingCache(tmp_path / "d.sqlite", dtype="float64") as cache:
        cache.put("m", "t", [value])
        assert cache.get("m", "t") == [value]


def test_reading_float64_rows_with_float32_cache(db):
    with EmbeddingCache(db, dtype="float64") as cache:
        cache.put("m", "t", [0.1])
    with EmbeddingCache(db) as cache:
        assert cache.get("m", "t") == [0.1]


def test_put_returns_stored_values(db, tmp_path):
    with EmbeddingCache(db) as cache:
        stored = cache.put_many("m", [("a", [0.1, 0.2]), ("b", [0.3, 0.4])])
        assert stored == cache.get_many("m", ["a", "b"])
        assert stored[0] != [0.1, 0.2]
        assert cache.put_many("m", []) == []
    with EmbeddingCache(tmp_path / "d.sqlite", dtype="float64") as cache:
        assert cache.put("m", "a", [0.1, 0.2]) == [0.1, 0.2]


def test_rejects_bad_dtype(db):
    with pytest.raises(ValueError, match="dtype"):
        EmbeddingCache(db, dtype="int8")


@pytest.mark.parametrize(
    "vector, error",
    [
        ([], ValueError),
        ([1.0, float("nan")], ValueError),
        ([float("inf")], ValueError),
        ([1e300], ValueError),
        (["a"], TypeError),
        (None, TypeError),
    ],
)
def test_rejects_invalid_vectors(db, vector, error):
    with EmbeddingCache(db) as cache:
        with pytest.raises(error):
            cache.put("m", "t", vector)
        assert len(cache) == 0


def test_bad_vector_in_batch_writes_nothing(db):
    with EmbeddingCache(db) as cache:
        with pytest.raises(ValueError):
            cache.put_many("m", [("a", [1.0]), ("b", [float("nan")])])
        assert len(cache) == 0


def test_rejects_non_string_text(db):
    with EmbeddingCache(db) as cache, pytest.raises(TypeError):
        cache.put("m", b"bytes", [1.0])


@pytest.mark.parametrize("model", ["", "   ", None])
def test_rejects_empty_model(db, model):
    with EmbeddingCache(db) as cache, pytest.raises(ValueError, match="model"):
        cache.get(model, "t")


def test_dimension_must_match_within_a_model(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "a", [1.0, 2.0])
        with pytest.raises(ValueError, match="same dimension"):
            cache.put("m", "b", [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="same dimension"):
            cache.put_many("other", [("a", [1.0]), ("b", [1.0, 2.0])])
        cache.put("other", "a", [1.0, 2.0, 3.0])


def test_dimension_check_sees_rows_written_by_another_connection(db):
    with EmbeddingCache(db) as first, EmbeddingCache(db) as second:
        first.put("m", "a", [1.0, 2.0])
        with pytest.raises(ValueError, match="same dimension"):
            second.put("m", "b", [1.0])


def test_dimension_check_after_another_connection_refills_model(db):
    with EmbeddingCache(db) as first, EmbeddingCache(db) as second:
        first.put("m", "a", [1.0, 2.0])
        second.delete(model="m")
        second.put("m", "b", [1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="same dimension"):
            first.put("m", "c", [1.0, 2.0])
        first.put("m", "c", [4.0, 5.0, 6.0])


@pytest.mark.parametrize("text", [None, 1, b"bytes"])
def test_lookup_rejects_non_string_text(db, text):
    with EmbeddingCache(db) as cache, pytest.raises(TypeError, match="str"):
        cache.get_many("m", ["ok", text])


def test_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "nested" / "dir" / "cache.sqlite"
    with EmbeddingCache(path) as cache:
        cache.put("m", "t", [1.0])
    assert path.exists()


def test_open_error_names_the_path(tmp_path):
    path = tmp_path / "not-a-db.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 100)
    with pytest.raises(sqlite3.DatabaseError, match="not-a-db.sqlite"):
        EmbeddingCache(path)


def test_table_is_a_rowid_table(db):
    EmbeddingCache(db).close()
    with sqlite3.connect(db) as conn:
        conn.execute("SELECT rowid FROM embeddings").fetchall()


def test_lone_surrogates_are_hashable(db):
    text = "bad \udcff byte"
    with EmbeddingCache(db) as cache:
        cache.put("m", text, [1.0])
        assert cache.get("m", text) == [1.0]
    assert text_hash(text) != text_hash("bad  byte")


def test_put_replaces_existing_vector(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "t", [1.0])
        cache.put("m", "t", [2.0])
        assert cache.get("m", "t") == [2.0]
        assert len(cache) == 1


def test_models_reports_stats(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("b", [("x", [1.0, 2.0]), ("y", [3.0, 4.0])])
        cache.put("a", "x", [1.0])
        assert cache.models() == [ModelStats("a", 1, 1, 4), ModelStats("b", 2, 2, 16)]


def test_delete_by_model_and_age(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("a", [("x", [1.0]), ("y", [1.0])])
        cache.put("b", "x", [1.0])
        cache.put("b", "old", [1.0])
        with sqlite3.connect(db) as conn:
            conn.execute(
                "UPDATE embeddings SET created_at = ? WHERE model = 'b' AND text_hash = ?",
                (time.time() - 7200, text_hash("old")),
            )
        assert cache.delete(model="a") == 2
        assert cache.get("a", "x") is None
        assert cache.delete(older_than=3600) == 1
        assert cache.get("b", "old") is None
        assert cache.get("b", "x") == [1.0]


def test_delete_all_then_new_dimension_allowed(db):
    with EmbeddingCache(db) as cache:
        cache.put("m", "x", [1.0])
        assert cache.delete() == 1
        cache.put("m", "x", [1.0, 2.0])


@pytest.mark.parametrize("older_than", [-1, float("nan"), float("inf")])
def test_delete_rejects_bad_age(db, older_than):
    with EmbeddingCache(db) as cache, pytest.raises(ValueError):
        cache.delete(older_than=older_than)


def test_in_memory_cache():
    with EmbeddingCache(":memory:") as cache:
        cache.put("m", "t", [1.0])
        assert cache.get("m", "t") == [1.0]


def test_uses_wal_journal(db):
    EmbeddingCache(db).close()
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    conn.close()


def test_rejects_unknown_schema_version(db):
    EmbeddingCache(db).close()
    conn = sqlite3.connect(db)
    with conn:
        conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.close()
    with pytest.raises(RuntimeError, match="schema version 99"):
        EmbeddingCache(db)


def test_concurrent_threads(db):
    with EmbeddingCache(db) as cache:

        def work(n: int) -> None:
            for i in range(50):
                cache.put("m", f"{n}-{i}", [float(i)])
                assert cache.get("m", f"{n}-{i}") == [float(i)]

        threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(cache) == 200


def test_repr(db):
    with EmbeddingCache(db) as cache:
        assert "float32" in repr(cache)


def test_vacuum_shrinks_file_after_delete(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("m", [(str(i), [float(i)] * 256) for i in range(500)])
        before = cache.disk_usage()
        assert before > 500 * 256 * 4
        cache.delete()
        cache.vacuum()
        assert cache.disk_usage() < before / 10


def test_disk_usage_in_memory():
    with EmbeddingCache(":memory:") as cache:
        assert cache.disk_usage() == 0


def test_vacuum_reports_blocked_checkpoint(db):
    with EmbeddingCache(db) as cache:
        cache.put_many("m", [(str(i), [1.0] * 64) for i in range(50)])
        assert cache.vacuum() is True
        reader = sqlite3.connect(db)
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        try:
            cache.delete()
            assert cache.vacuum() is False
        finally:
            reader.close()
        assert cache.vacuum() is True


def test_vacuum_in_memory():
    with EmbeddingCache(":memory:") as cache:
        assert cache.vacuum() is True
