"""Code chunking, incremental indexing and hybrid retrieval tests."""

from __future__ import annotations

import array
import os
import sqlite3
from datetime import datetime

import pytest

from castorcoder.index import (
    CodeIndex,
    HashingEmbedder,
    OpenAIEmbedder,
    chunk_file,
    make_embedder,
)
from castorcoder.index.chunker import Chunk
from castorcoder.index.retriever import SearchHit, hybrid_search, render_hits
from castorcoder.tools.search_code import SearchCodeTool


def _stamp(*args: int) -> float:
    return datetime(*args).timestamp()


def _touch(path, *args: int) -> float:
    value = _stamp(*args)
    os.utime(path, (value, value))
    return value


def test_python_chunking_preserves_symbols_and_lines(tmp_path):
    source = tmp_path / "sample.py"
    source.write_text(
        "import os\n\n\n"
        "def greet(name):\n"
        "    return 'hi ' + name\n\n\n"
        "class Calculator:\n"
        "    def add(self, a, b):\n"
        "        return a + b\n"
    )
    chunks = chunk_file(source, rel_path="sample.py")
    symbols = {chunk.symbol for chunk in chunks}
    assert "<module>" in symbols
    assert "greet" in symbols
    assert "Calculator" in symbols
    greet = next(chunk for chunk in chunks if chunk.symbol == "greet")
    assert greet.start_line == 4
    assert "return 'hi ' + name" in greet.content


def test_markdown_chunking_by_heading(tmp_path):
    source = tmp_path / "guide.md"
    source.write_text("# Title\n\nIntro.\n\n## Install\n\nRun pip install.\n")
    chunks = chunk_file(source, rel_path="guide.md")
    symbols = {chunk.symbol for chunk in chunks}
    assert "Title" in symbols
    assert "Install" in symbols
    install = next(chunk for chunk in chunks if chunk.symbol == "Install")
    assert "pip install" in install.content


def test_embedder_is_deterministic_and_discriminative():
    embedder = HashingEmbedder(dim=64)
    first, second, different = embedder.embed(["workspace path", "workspace path", "memory store"])
    assert first == second
    assert first != different


def test_incremental_index_update(tmp_path):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "app.py").write_text("def run():\n    return 1\n")
    index = CodeIndex(workspace, db_path=tmp_path / "db" / "index.db", auto_build=False)

    first = index.update()
    assert first.files_indexed == 1
    assert first.chunks >= 1

    second = index.update()
    assert second.files_indexed == 0
    assert second.files_unchanged == 1

    (workspace / "app.py").write_text("def run():\n    return 2\n")
    third = index.update()
    assert third.files_indexed == 1

    (workspace / "app.py").unlink()
    fourth = index.update()
    assert fourth.files_removed == 1


def test_hybrid_search_and_tool(tmp_path):
    (tmp_path / "workspace.py").write_text(
        "class Workspace:\n"
        "    def validate_path(self, candidate):\n"
        "        return candidate\n"
    )
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()
    hits = hybrid_search(index.store, "validate workspace path", k=3)
    assert hits
    assert hits[0].chunk.path == "workspace.py"
    assert "bm25" in hits[0].sources and "vector" in hits[0].sources

    output = SearchCodeTool(index).execute(query="validate path", k=2)
    assert "workspace.py:" in output

    bm25_only = hybrid_search(index.store, "validate workspace path", k=3, mode="bm25")
    assert bm25_only and all(hit.sources == ("bm25",) for hit in bm25_only)
    excluded = hybrid_search(
        index.store,
        "validate workspace path",
        k=3,
        exclude_prefixes=("workspace.py",),
    )
    assert excluded == []


def test_index_skips_binary_and_noise(tmp_path):
    (tmp_path / "good.py").write_text("value = 1\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "noise.py").write_text("value = 2\n")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\x00\x00")
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    stats = index.update()
    assert stats.files_indexed == 1
    assert index.store.stats()["chunks"] >= 1


def test_large_function_and_class_are_split(tmp_path):
    body = "\n".join(f"    value_{index} = {index}" for index in range(500))
    source = tmp_path / "big.py"
    source.write_text(f"def big():\n{body}\n\nclass Large:\n" + "\n".join(
        f"    def method_{index}(self):\n        return {index}" for index in range(100)
    ) + "\n")
    chunks = chunk_file(source, rel_path="big.py", max_chars=1_000)
    big_chunks = [chunk for chunk in chunks if chunk.symbol.startswith("big")]
    large_chunks = [chunk for chunk in chunks if chunk.symbol.startswith("Large.method")]
    assert len(big_chunks) > 1
    assert any("#" in chunk.symbol for chunk in big_chunks)
    assert large_chunks


def test_generic_window_markdown_preamble_and_syntax_fallback(tmp_path):
    generic = tmp_path / "data.txt"
    generic.write_text("\n".join(f"line {index}" for index in range(150)))
    windows = chunk_file(generic, rel_path="data.txt", max_chars=500)
    assert len(windows) > 1

    markdown = tmp_path / "notes.md"
    markdown.write_text("Preamble text.\n\n# Heading\nBody.\n")
    chunks = chunk_file(markdown, rel_path="notes.md")
    assert any(chunk.symbol == "<preamble>" for chunk in chunks)

    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n")
    fallback = chunk_file(broken, rel_path="broken.py")
    assert fallback and fallback[0].kind == "text"


def test_store_clear_and_missing_chunks(tmp_path):
    (tmp_path / "app.py").write_text("def run():\n    return 1\n")
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()
    assert index.store.get_chunk_map([]) == {}
    assert index.store.get_chunks(["missing"]) == []
    index.clear()
    assert index.store.stats()["chunks"] == 0
    assert index.store.known_file_hashes() == {}


def _write_revision(path, revision: str, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    if revision == "old":
        _touch(path, 2023, 6, 1)
    else:
        _touch(path, 2025, 6, 1)


def test_temporal_search_reaches_archived_revision(tmp_path):
    source = tmp_path / "client.py"
    _write_revision(
        source,
        "old",
        "DEFAULT_RETRY_ATTEMPTS_LEGACY = 3\n\n\n"
        "def retry_limit_legacy() -> int:\n"
        "    \"\"\"Maximum retry attempts for a failed http request.\"\"\"\n"
        "    return DEFAULT_RETRY_ATTEMPTS_LEGACY\n",
    )
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()

    _write_revision(
        source,
        "new",
        "DEFAULT_RETRY_ATTEMPTS = 5\n\n\n"
        "def retry_limit() -> int:\n"
        "    \"\"\"Maximum retry attempts for a failed http request.\"\"\"\n"
        "    return DEFAULT_RETRY_ATTEMPTS\n",
    )
    index.update()
    assert index.store.stats()["versions"] >= 1

    old = index.search(
        "maximum retry attempts for a failed http request",
        k=5,
        mode="temporal",
        as_of="2024-03-01",
    )
    assert old and old[0].chunk.symbol == "retry_limit_legacy"
    assert old[0].chunk.historical
    assert old[0].temporal_score == 1.0

    recent = index.search(
        "maximum retry attempts for a failed http request",
        k=5,
        mode="temporal",
        as_of="2026-01-01",
    )
    assert recent and recent[0].chunk.symbol == "retry_limit"
    assert not recent[0].chunk.historical

    baseline = index.search("maximum retry attempts for a failed http request", k=5)
    assert baseline and all(not hit.chunk.historical for hit in baseline)
    assert baseline[0].chunk.symbol == "retry_limit"

    output = SearchCodeTool(index).execute(
        query="maximum retry attempts", k=2, as_of="2024-03-01"
    )
    assert "historical=" in output and "retry_limit_legacy" in output


def test_future_content_is_excluded_for_past_as_of(tmp_path):
    source = tmp_path / "future.py"
    source.write_text("def new_policy():\n    return 1\n")
    _touch(source, 2025, 6, 1)
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()

    assert index.search("policy", k=5, mode="temporal", as_of="2024-01-01") == []
    assert index.search("policy", k=5, mode="temporal", as_of="2026-01-01")


def test_history_can_be_disabled(tmp_path):
    source = tmp_path / "policy.py"
    source.write_text("def policy_v1():\n    return 1\n")
    _touch(source, 2023, 1, 1)
    index = CodeIndex(
        tmp_path,
        db_path=tmp_path / "db" / "index.db",
        auto_build=False,
        history=False,
    )
    index.update()
    source.write_text("def policy_v2():\n    return 2\n")
    _touch(source, 2025, 1, 1)
    index.update()
    assert index.store.stats()["versions"] == 0
    assert index.search("policy", k=5, mode="temporal", as_of="2024-01-01") == []


def test_prune_versions_drops_old_revisions(tmp_path):
    source = tmp_path / "policy.py"
    source.write_text("def policy_v1():\n    return 1\n")
    _touch(source, 2023, 1, 1)
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()
    source.write_text("def policy_v2():\n    return 2\n")
    _touch(source, 2025, 1, 1)
    index.update()
    assert index.store.stats()["versions"] >= 1

    assert index.store.prune_versions(0) == 0
    removed = index.store.prune_versions(30, now=_stamp(2026, 1, 1))
    assert removed >= 1
    assert index.store.stats()["versions"] == 0


def test_store_like_fallback_and_history_cleanup(tmp_path):
    source = tmp_path / "client.py"
    _write_revision(
        source,
        "old",
        "def retry_limit_legacy():\n    return 3\n",
    )
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()
    _write_revision(
        source,
        "new",
        "def retry_limit():\n    return 5\n",
    )
    index.update()
    store = index.store

    assert store.search_lexical("!!!", limit=5) == []
    assert store.search_versions_lexical("!!!", as_of=_stamp(2024, 1, 1), limit=5) == []

    store.fts_enabled = False
    store.versions_fts_enabled = False
    assert store.search_lexical("retry", limit=5)
    assert store.search_versions_lexical(
        "legacy", as_of=_stamp(2024, 1, 1), limit=5
    )

    store.versions_fts_enabled = True
    index.clear()
    assert store.stats()["versions"] == 0
    assert store.search_lexical("retry", limit=5) == []


def test_archive_survives_legacy_rows_without_metadata(tmp_path):
    source = tmp_path / "client.py"
    _write_revision(source, "old", "def retry_limit_legacy():\n    return 3\n")
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()

    with sqlite3.connect(index.db_path) as connection:
        connection.execute(
            "UPDATE chunks SET valid_from = NULL, updated_at = ?",
            (_stamp(2023, 6, 1),),
        )
        connection.execute("DELETE FROM embeddings")
    _write_revision(source, "new", "def retry_limit():\n    return 5\n")
    index.update()

    store = index.store
    assert store.stats()["versions"] >= 1
    assert store.search_versions_lexical(
        "legacy", as_of=_stamp(2024, 1, 1), limit=5
    )

    with sqlite3.connect(index.db_path) as connection:
        connection.execute(
            "UPDATE chunk_versions SET model = ?", (store.embedder.name,)
        )
    vector = [0.0] * store.embedder.dim
    assert store.search_versions_vectors(
        vector, as_of=_stamp(2024, 1, 1), limit=5
    ) == []

    with sqlite3.connect(index.db_path) as connection:
        connection.execute(
            "UPDATE chunk_versions SET vector = ?",
            (array.array("f", [0.1, 0.2]).tobytes(),),
        )
    assert store.search_versions_vectors(
        vector, as_of=_stamp(2024, 1, 1), limit=5
    ) == []


def test_hybrid_search_empty_store_and_filters(tmp_path):
    (tmp_path / "empty").mkdir()
    empty = CodeIndex(
        tmp_path / "empty",
        db_path=tmp_path / "empty-db" / "index.db",
        auto_build=False,
    )
    assert hybrid_search(empty.store, "anything") == []

    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "app.py").write_text(
        "def validate_path(candidate):\n    return candidate\n"
    )
    index = CodeIndex(repository, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()

    assert hybrid_search(index.store, "   ") == []
    assert hybrid_search(index.store, "validate path", path_prefix="other/") == []
    disabled = hybrid_search(
        index.store, "validate path as of 2024-03-01", temporal=False
    )
    assert disabled


def test_archive_skips_zero_length_intervals(tmp_path):
    source = tmp_path / "policy.py"
    source.write_text("def policy_v1():\n    return 1\n")
    _touch(source, 2025, 6, 1)
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    index.update()
    before = index.store.stats()["versions"]

    # Rewrite the content but keep the old mtime: the revision has no
    # measurable validity interval, so it must not be archived.
    source.write_text("def policy_v2():\n    return 2\n")
    _touch(source, 2025, 6, 1)
    index.update()
    assert index.store.stats()["versions"] == before

    assert index.store.search_vectors([]) == []


def test_openai_embedder_batches_with_a_fake_client(monkeypatch):
    import sys
    import types

    calls: list[tuple[str, list[str]]] = []

    class FakeEmbeddings:
        def create(self, model, input):
            calls.append((model, list(input)))
            return types.SimpleNamespace(
                data=[
                    types.SimpleNamespace(embedding=[float(len(text)), 1.0])
                    for text in input
                ]
            )

    class FakeClient:
        def __init__(self, **kwargs):
            self.embeddings = FakeEmbeddings()

    module = types.ModuleType("openai")
    module.OpenAI = FakeClient
    monkeypatch.setitem(sys.modules, "openai", module)

    embedder = OpenAIEmbedder(model="text-embedding-fake", api_key="test")
    vectors = embedder.embed(["x"] * 70)
    assert len(vectors) == 70
    assert embedder.dim == 2
    assert [len(batch) for _, batch in calls] == [64, 6]
    assert make_embedder("openai:text-embedding-fake", api_key="test").name.startswith(
        "openai:"
    )


def test_embedder_factories_and_validation():
    assert make_embedder("hash:64").dim == 64
    assert make_embedder("default").name == "hash-384"
    with pytest.raises(ValueError):
        make_embedder("unknown")
    with pytest.raises(ValueError):
        HashingEmbedder(dim=8)


def test_render_hits_marks_history_and_truncates():
    historical = Chunk(
        path="client.py",
        symbol="legacy",
        kind="function",
        start_line=1,
        end_line=2,
        content="x" * 400,
        valid_from=_stamp(2023, 6, 1),
        valid_to=_stamp(2025, 6, 1),
        historical=True,
    )
    hit = SearchHit(
        chunk=historical,
        score=0.5,
        sources=("bm25",),
        semantic_score=0.7,
        temporal_score=1.0,
    )
    text = render_hits([hit], max_chars=300)
    assert "historical=" in text and "temporal=1.00" in text
    assert "chunk truncated" in text

    exhausted = render_hits([hit], max_chars=20)
    assert "result budget exhausted" in exhausted
    assert render_hits([]).startswith("No matching code")


def test_index_temporal_toggle_and_editor_temp_files(tmp_path):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "app.py").write_text("def run():\n    return 1\n")
    (repository / "notes.tmp").write_text("scratch\n")
    (repository / "backup~").write_text("scratch\n")

    disabled = CodeIndex(
        repository,
        db_path=tmp_path / "disabled-db" / "index.db",
        auto_build=False,
        temporal=False,
    )
    stats = disabled.update()
    assert stats.files_indexed == 1
    assert disabled.search("run", temporal=True)

    enabled = CodeIndex(
        repository,
        db_path=tmp_path / "enabled-db" / "index.db",
        auto_build=False,
    )
    enabled.update()
    assert enabled.search("run", temporal=True)
    assert enabled.stats()["history"] is True
