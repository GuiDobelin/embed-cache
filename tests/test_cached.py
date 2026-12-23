import pytest

from embed_cache import CachedEmbedder, EmbeddingCache


def test_only_misses_are_embedded(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        first = embed(["a", "bb"])
        second = embed(["bb", "ccc", "a"])
    assert fake.calls == [["a", "bb"], ["ccc"]]
    assert second[0] == first[1]
    assert second[2] == first[0]
    assert embed.info.hits == 2
    assert embed.info.misses == 3
    assert embed.info.calls == 2


def test_survives_restart(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        before = embed(["hello"])
    with CachedEmbedder(fake, db, model="fake") as embed:
        assert embed(["hello"]) == before
    assert len(fake.calls) == 1


def test_duplicates_in_one_call_embedded_once(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        vectors = embed(["a", "a", "b", "a"])
    assert fake.calls == [["a", "b"]]
    assert vectors[0] == vectors[1] == vectors[3]
    assert embed.info.misses == 2


def test_fresh_vectors_equal_cached_ones(db):
    def embed_fn(texts):
        return [[0.1, 0.2] for _ in texts]

    with CachedEmbedder(embed_fn, db, model="m") as embed:
        fresh = embed(["x"])
        assert embed(["x"]) == fresh


def test_results_are_independent_lists(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        vectors = embed(["a", "a"])
        vectors[0].append(1.0)
        assert vectors[1] != vectors[0]
        assert len(embed(["a"])[0]) == fake.dim


def test_models_are_separate_namespaces(db, fake):
    with EmbeddingCache(db) as cache:
        CachedEmbedder(fake, cache, model="one")(["a"])
        CachedEmbedder(fake, cache, model="two")(["a"])
    assert len(fake.calls) == 2


def test_batch_size_and_partial_progress(db):
    calls = []

    def flaky(texts):
        calls.append(list(texts))
        if "boom" in texts:
            raise RuntimeError("API down")
        return [[1.0] for _ in texts]

    with CachedEmbedder(flaky, db, model="m", batch_size=2) as embed:
        with pytest.raises(RuntimeError):
            embed(["a", "b", "c", "boom"])
        assert calls == [["a", "b"], ["c", "boom"]]
        calls.clear()
        embed(["a", "b"])
        assert calls == []


def test_empty_input_does_not_call(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        assert embed([]) == []
    assert fake.calls == []


def test_all_hits_does_not_call(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        embed(["a"])
        embed(["a", "a"])
    assert len(fake.calls) == 1


def test_embed_one(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        assert embed.embed_one("abc") == embed(["abc"])[0]


def test_accepts_tuple_and_generator(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed:
        assert embed(("a", "b")) == embed(t for t in ["a", "b"])


@pytest.mark.parametrize("texts", ["abc", b"abc"])
def test_rejects_single_string(db, fake, texts):
    with CachedEmbedder(fake, db, model="fake") as embed, pytest.raises(TypeError):
        embed(texts)


def test_rejects_non_string_items(db, fake):
    with CachedEmbedder(fake, db, model="fake") as embed, pytest.raises(TypeError):
        embed(["a", 1])


def test_wrong_vector_count_is_an_error(db):
    with CachedEmbedder(lambda texts: [[1.0]], db, model="m") as embed:
        with pytest.raises(ValueError, match="1 vectors for 2 texts"):
            embed(["a", "b"])
        assert len(embed.cache) == 0


def test_non_iterable_result_is_an_error(db):
    embed = CachedEmbedder(lambda texts: None, db, model="m")
    with embed, pytest.raises(TypeError, match="NoneType"):
        embed(["a"])


def test_accepts_tuples_of_numbers(db):
    with CachedEmbedder(lambda texts: tuple((1, 2) for _ in texts), db, model="m") as embed:
        assert embed(["a"]) == [[1.0, 2.0]]


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_rejects_bad_batch_size(db, fake, batch_size):
    with pytest.raises(ValueError):
        CachedEmbedder(fake, db, model="m", batch_size=batch_size)


@pytest.mark.parametrize("model", ["", " "])
def test_rejects_empty_model(db, fake, model):
    with pytest.raises(ValueError):
        CachedEmbedder(fake, db, model=model)


def test_rejects_non_callable(db):
    with pytest.raises(TypeError):
        CachedEmbedder("not callable", db, model="m")


def test_shared_cache_is_not_closed(db, fake):
    with EmbeddingCache(db) as cache:
        with CachedEmbedder(fake, cache, model="m") as embed:
            embed(["a"])
        assert cache.get("m", "a") is not None
