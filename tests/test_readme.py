import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_example_output_matches_readme(capsys, monkeypatch):
    # Don't actually sleep in the stand-in embedding API.
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    runpy.run_path(str(ROOT / "examples" / "reindex.py"), run_name="__main__")
    output = capsys.readouterr().out
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"$ python examples/reindex.py\n{output}```" in readme


def test_readme_store_snippet_runs(tmp_path, monkeypatch):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start = readme.index("```python\nfrom embed_cache import EmbeddingCache")
    code = readme[start + len("```python\n") : readme.index("```", start + 10)]
    monkeypatch.chdir(tmp_path)
    exec(compile(code, "README.md", "exec"), {})
    assert (tmp_path / "cache.sqlite").exists()
