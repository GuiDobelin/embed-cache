import pytest


class FakeEmbedder:
    """Deterministic offline embedder that records every call."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(t)) + i * 0.1 for i in range(self.dim)] for t in texts]

    @property
    def embedded(self) -> list[str]:
        return [t for call in self.calls for t in call]


@pytest.fixture
def fake():
    return FakeEmbedder()


@pytest.fixture
def db(tmp_path):
    return tmp_path / "cache.sqlite"
