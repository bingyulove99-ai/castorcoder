"""Hierarchical memory: migration, layers, bi-temporal validity and decay."""

from __future__ import annotations

import hashlib
import sqlite3
import time

import pytest

from castorcoder.agent import AgentStats
from castorcoder.memory import (
    MEMORY_LAYERS,
    MemoryStore,
    MemoryWriter,
    build_context,
    default_layer,
)
from castorcoder.memory.gate import SlotGate
from castorcoder.memory.models import MemoryHit, MemoryRecord
from castorcoder.tools.memory import SearchMemoryTool, UpdateMemoryTool


def _store(tmp_path, workspace="test"):
    return MemoryStore(tmp_path / "memory.db", workspace=workspace)


def _legacy_db(path, workspace="test"):
    content = "Legacy convention: always run ruff before committing"
    created = time.time() - 1_000
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE memories (
            id TEXT PRIMARY KEY,
            workspace TEXT NOT NULL,
            kind TEXT NOT NULL,
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT '',
            tags TEXT NOT NULL DEFAULT '',
            confidence REAL NOT NULL DEFAULT 0.5,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            expires_at REAL,
            superseded_by TEXT
        );
        CREATE VIRTUAL TABLE memories_fts USING fts5(
            id UNINDEXED, workspace UNINDEXED, content, kind
        );
        """
    )
    connection.execute(
        "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
        (
            "legacy-1",
            workspace,
            "convention",
            content,
            hashlib.sha256(content.lower().encode()).hexdigest(),
            "user",
            "",
            0.8,
            created,
            created,
        ),
    )
    connection.execute(
        "INSERT INTO memories_fts (id, workspace, content, kind) VALUES (?, ?, ?, ?)",
        ("legacy-1", workspace, content, "convention"),
    )
    connection.commit()
    connection.close()
    return created


def test_legacy_database_migrates_in_place(tmp_path):
    path = tmp_path / "memory.db"
    created = _legacy_db(path)
    store = MemoryStore(path, workspace="test")

    record = store.get("legacy-1")
    assert record is not None
    assert record.layer == "semantic"
    assert record.scope == "workspace"
    assert record.valid_from == pytest.approx(created)
    assert store.search("ruff")
    assert store.stats()["layers"]["semantic"] == 1
    assert set(store.stats()["layers"]) == set(MEMORY_LAYERS)


def test_layer_mapping_and_session_visibility(tmp_path):
    store = _store(tmp_path)
    assert default_layer("episode") == "episodic"
    assert default_layer("lesson") == "procedural"
    assert default_layer("fact", "session") == "working"

    store.session_id = "s1"
    scratch, _ = store.add(
        "Session scratch note about cache invalidation",
        kind="fact",
        scope="session",
        confidence=0.8,
    )
    durable, _ = store.add("Workspace fact about cache invalidation", kind="fact")
    assert scratch.effective_layer() == "working"
    assert scratch.session_id == "s1"
    assert durable.effective_layer() == "semantic"

    visible = {hit.record.id for hit in store.search("cache invalidation", session_id="s1")}
    hidden = {hit.record.id for hit in store.search("cache invalidation", session_id="s2")}
    assert scratch.id in visible
    assert scratch.id not in hidden
    assert durable.id in visible and durable.id in hidden

    store.search("cache invalidation", session_id="s1")
    store.search("cache invalidation", session_id="s1")
    result = store.consolidate()
    assert result["promoted"] >= 1
    promoted = store.get(scratch.id)
    assert promoted is not None
    assert promoted.scope == "workspace"
    assert promoted.session_id == ""
    assert promoted.effective_layer() == "semantic"


def test_revise_creates_history_and_as_of_search(tmp_path):
    store = _store(tmp_path)
    old, _ = store.add("Deploy uses blue-green rollout", kind="decision", confidence=0.8)
    before_revision = time.time()
    time.sleep(0.01)

    new, created = store.revise(old.id, "Deploy uses canary rollout", confidence=0.9)
    assert created and new is not None
    closed = store.get(old.id)
    assert closed is not None
    assert closed.superseded_by == new.id
    assert closed.effective_layer() == "archive"
    assert closed.valid_to is not None

    current = store.search("deploy rollout")
    assert {hit.record.content for hit in current} == {"Deploy uses canary rollout"}

    history = store.search("deploy rollout", as_of=before_revision)
    assert any(
        hit.record.content == "Deploy uses blue-green rollout" and hit.historical
        for hit in history
    )

    unchanged, revised = store.revise(new.id, new.content)
    assert unchanged is not None and unchanged.id == new.id
    assert revised is False


def test_search_tracks_access_and_layer_filter(tmp_path):
    store = _store(tmp_path)
    record, _ = store.add(
        "Use pytest fixtures for database tests",
        kind="convention",
        confidence=0.9,
    )
    lesson, _ = store.add("Always inspect the failure before retrying", kind="lesson")
    hits = store.search("pytest fixtures database")
    assert hits and hits[0].record.id == record.id
    assert store.get(record.id).access_count == 1

    procedural = store.search("retrying failure", layer="procedural")
    assert [hit.record.id for hit in procedural] == [lesson.id]
    assert all(
        hit.record.effective_layer() == "procedural" for hit in procedural
    )


def test_consolidate_merges_duplicates_and_archives_stale(tmp_path):
    store = _store(tmp_path)
    keeper, _ = store.add(
        "Use ruff to lint the project", kind="convention", confidence=0.9
    )
    duplicate, _ = store.add(
        "Use ruff to lint the project.", kind="convention", confidence=0.6
    )
    result = store.consolidate()
    assert result["merged"] == 1
    assert store.get(duplicate.id).superseded_by == keeper.id
    assert store.stats()["active"] == 1

    stale, _ = store.add("Old episode about a transient failure", kind="episode", confidence=0.4)
    old = time.time() - 200 * 86_400
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE memories SET created_at = ?, updated_at = ?, access_count = 0 "
            "WHERE id = ?",
            (old, old, stale.id),
        )
    result = store.consolidate()
    assert result["archived"] == 1
    assert store.get(stale.id).effective_layer() == "archive"
    assert store.stats()["archived"] == 2  # the merged duplicate and the stale episode


def test_build_context_respects_layers_and_budget(tmp_path):
    store = _store(tmp_path)
    store.session_id = "s1"
    store.add("Release process uses signed tags", kind="convention", confidence=0.9)
    store.add("Release failed because of a flaky test", kind="error", confidence=0.7)
    store.add("Release checklist: run tests then publish", kind="lesson", confidence=0.8)
    store.add(
        "Release scratch note for this session",
        kind="fact",
        scope="session",
        confidence=0.8,
    )

    context = build_context(
        store,
        "release process",
        k=6,
        max_chars=500,
        session_id="s1",
        layers=("working", "episodic", "semantic"),
    )
    assert context
    assert len(context.text) <= 500
    assert "layer=" in context.text
    assert all(
        store.get(memory_id).effective_layer() != "procedural"
        for memory_id in context.memory_ids
    )


def test_slot_gate_caps_each_layer():
    hits = [
        MemoryHit(
            MemoryRecord(str(index), "episode", f"episode {index}", layer="episodic"),
            score=1.0,
            sources=(),
        )
        for index in range(8)
    ]
    filtered = SlotGate(threshold=0.0).filter_hits(hits)
    assert len(filtered) == 6


def test_memory_tools_support_revision_and_consolidation(tmp_path):
    store = _store(tmp_path)
    update = UpdateMemoryTool(store)
    search = SearchMemoryTool(store)

    record, _ = store.add("Prefer JSON configuration files", kind="preference")
    output = update.execute(
        action="update",
        memory_id=record.id,
        content="Prefer TOML configuration files",
    )
    assert "Revised memory" in output
    assert "TOML" in search.execute(query="configuration files")
    assert "layer=" in search.execute(query="configuration files")
    assert "No relevant" in search.execute(
        query="configuration files", as_of="2000-01-01"
    )
    assert "Consolidated" in update.execute(action="consolidate")
    assert "Memory not found" in update.execute(
        action="update", memory_id="missing", content="replacement text"
    )


def test_writer_assigns_layers_and_importance(tmp_path):
    store = _store(tmp_path)
    messages = [
        {"role": "user", "content": "Always run ruff before committing."},
        {"role": "tool", "content": "Error: pytest failed with exit code 1"},
        {"role": "assistant", "content": "The root cause is a missing import."},
    ]
    written = MemoryWriter(store).distill(
        messages,
        AgentStats(run_id="run-1", tool_calls=1, rounds=2),
        prompt="Always run ruff before committing.",
        changed_paths=["app.py"],
    )
    assert written
    records = {record.kind: record for record in store.list(limit=20)}
    assert records["episode"].effective_layer() == "episodic"
    assert records["episode"].importance == pytest.approx(0.4)
    assert records["preference"].effective_layer() == "semantic"
    assert records["preference"].importance == pytest.approx(0.9)
    assert records["error"].effective_layer() == "episodic"


def test_gc_legacy_semantics_are_preserved(tmp_path):
    store = _store(tmp_path)
    expired, _ = store.add("This memory already expired.", ttl_days=-1)
    assert store.get(expired.id) is not None
    assert store.gc() == 1
    assert store.get(expired.id) is None
