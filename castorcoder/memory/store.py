"""SQLite-backed hierarchical long-term memory.

The store implements five cognitive layers on one table:

* ``working``    - session-scoped scratch memories with a short lifespan;
* ``episodic``   - what happened during a run (episodes, errors);
* ``semantic``   - stable facts, decisions, conventions and preferences;
* ``procedural`` - reusable lessons and skills;
* ``archive``    - superseded or decayed records kept for audit and as-of
  queries.

Retrieval stays hybrid (FTS5 BM25 + vector with reciprocal rank fusion), but
now understands layers, session visibility, salience and bi-temporal validity.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import heapq
import math
import re
import sqlite3
import time
from pathlib import Path

from ..index.embedder import Embedder, HashingEmbedder
from ..ranking import rrf_fuse
from .models import (
    DEFAULT_IMPORTANCE,
    MEMORY_LAYERS,
    MemoryHit,
    MemoryRecord,
    default_layer,
)

_QUERY_TOKEN = re.compile(r"[A-Za-z0-9_]+|[一-鿿]+")
_MEMORY_FTS = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
    "id UNINDEXED, workspace UNINDEXED, content, kind)"
)
_MEMORY_COLUMNS = (
    ("layer", "TEXT NOT NULL DEFAULT ''"),
    ("scope", "TEXT NOT NULL DEFAULT 'workspace'"),
    ("session_id", "TEXT NOT NULL DEFAULT ''"),
    ("importance", "REAL NOT NULL DEFAULT 0.5"),
    ("access_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_accessed", "REAL NOT NULL DEFAULT 0"),
    ("valid_from", "REAL NOT NULL DEFAULT 0"),
    ("valid_to", "REAL"),
)
_RECENCY_HALF_LIFE = 90 * 86_400.0


class MemoryStore:
    """Workspace-scoped memory with lexical + vector retrieval."""

    def __init__(
        self,
        path: str | Path,
        *,
        workspace: str,
        embedder: Embedder | None = None,
    ) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            ws_hash = hashlib.md5(workspace.encode("utf-8")).hexdigest()[:10]
            self.path = Path.home() / ".castorcoder" / "workspaces" / ws_hash / "memory.db"
            with contextlib.suppress(OSError):
                self.path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace = workspace
        self.embedder = embedder or HashingEmbedder()
        # The current session id scopes working memory without leaking it to
        # other conversations.  ``Agent.run`` keeps this in sync.
        self.session_id = ""
        self.fts_enabled = True
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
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
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    memory_id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                );
                """
            )
            # Databases created before the hierarchy upgrade lack these
            # columns; add them in place and backfill older rows.
            for column, declaration in _MEMORY_COLUMNS:
                self._ensure_column(connection, "memories", column, declaration)
            self._backfill_hierarchy(connection)
            # Superseded records must be allowed to share content with a new
            # revision, so dedupe only applies to active records.
            index_row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'index' "
                "AND name = 'idx_memories_dedupe'"
            ).fetchone()
            index_sql = (index_row["sql"] or "").upper() if index_row else ""
            if "WHERE" not in index_sql:
                connection.execute("DROP INDEX IF EXISTS idx_memories_dedupe")
            connection.executescript(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_memories_dedupe
                    ON memories(workspace, content_hash)
                    WHERE superseded_by IS NULL;
                CREATE INDEX IF NOT EXISTS idx_memories_kind
                    ON memories(workspace, kind);
                CREATE INDEX IF NOT EXISTS idx_memories_layer
                    ON memories(workspace, layer);
                CREATE INDEX IF NOT EXISTS idx_memories_scope
                    ON memories(workspace, scope, session_id);
                CREATE INDEX IF NOT EXISTS idx_memories_valid
                    ON memories(workspace, valid_from, valid_to);
                """
            )
            try:
                connection.execute(_MEMORY_FTS)
            except sqlite3.OperationalError:
                self.fts_enabled = False

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
    ) -> None:
        existing = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in existing:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    @staticmethod
    def _backfill_hierarchy(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT id, kind, scope, created_at, valid_from FROM memories "
            "WHERE layer = '' OR valid_from = 0"
        ).fetchall()
        for row in rows:
            scope = row["scope"] or "workspace"
            layer = default_layer(row["kind"], scope)
            valid_from = float(row["valid_from"] or row["created_at"] or 0.0)
            connection.execute(
                "UPDATE memories SET layer = ?, valid_from = ? WHERE id = ?",
                (layer, valid_from, row["id"]),
            )

    def add(
        self,
        content: str,
        *,
        kind: str = "fact",
        source: str = "",
        tags: tuple[str, ...] = (),
        confidence: float = 0.5,
        ttl_days: float | None = None,
        layer: str | None = None,
        scope: str = "workspace",
        session_id: str = "",
        importance: float | None = None,
    ) -> tuple[MemoryRecord, bool]:
        """Insert a memory, deduplicating by normalized content per workspace."""

        normalized = " ".join(content.split())
        if len(normalized) < 3:
            raise ValueError("memory content is too short")
        content_hash = hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()
        now = time.time()
        scope = scope if scope in {"workspace", "session"} else "workspace"
        session_id = session_id or self.session_id
        if scope == "session" and not session_id:
            scope = "workspace"
        layer = layer or default_layer(kind, scope)
        if layer not in MEMORY_LAYERS:
            raise ValueError(f"unknown memory layer: {layer}")
        importance_value = (
            DEFAULT_IMPORTANCE.get(kind, 0.5) if importance is None else importance
        )
        importance_value = max(0.0, min(1.0, float(importance_value)))
        if scope == "session" and ttl_days is None:
            ttl_days = 1.0
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT * FROM memories WHERE workspace = ? AND content_hash = ? "
                "AND superseded_by IS NULL",
                (self.workspace, content_hash),
            ).fetchone()
            if existing:
                confidence_value = max(float(existing["confidence"]), confidence)
                source_value = existing["source"] or source
                new_scope = existing["scope"] or "workspace"
                new_session = existing["session_id"] or ""
                new_layer = existing["layer"] or default_layer(
                    existing["kind"], new_scope
                )
                if scope == "workspace" and new_scope == "session":
                    new_scope = "workspace"
                    new_session = ""
                    new_layer = default_layer(existing["kind"], "workspace")
                new_importance = max(
                    float(existing["importance"] or 0.5), importance_value
                )
                connection.execute(
                    "UPDATE memories SET confidence = ?, source = ?, updated_at = ?, "
                    "scope = ?, session_id = ?, layer = ?, importance = ? "
                    "WHERE id = ?",
                    (
                        confidence_value,
                        source_value,
                        now,
                        new_scope,
                        new_session,
                        new_layer,
                        new_importance,
                        existing["id"],
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM memories WHERE id = ?", (existing["id"],)
                ).fetchone()
                return _row_to_record(row), False

            expires_at = now + ttl_days * 86_400 if ttl_days is not None else None
            identifier = self._insert(
                connection,
                content=normalized,
                content_hash=content_hash,
                kind=kind,
                layer=layer,
                scope=scope,
                session_id=session_id,
                source=source,
                tags=tags,
                confidence=confidence,
                importance=importance_value,
                expires_at=expires_at,
                now=now,
            )
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ?", (identifier,)
            ).fetchone()
        return _row_to_record(row), True

    def _insert(
        self,
        connection: sqlite3.Connection,
        *,
        content: str,
        content_hash: str,
        kind: str,
        layer: str,
        scope: str,
        session_id: str,
        source: str,
        tags: tuple[str, ...],
        confidence: float,
        importance: float,
        expires_at: float | None,
        now: float,
    ) -> str:
        identifier = hashlib.sha1(
            f"{self.workspace}|{content_hash}|{now}".encode()
        ).hexdigest()[:16]
        connection.execute(
            "INSERT INTO memories "
            "(id, workspace, kind, content, content_hash, source, tags, "
            "confidence, created_at, updated_at, expires_at, superseded_by, "
            "layer, scope, session_id, importance, access_count, last_accessed, "
            "valid_from, valid_to) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, 0, 0, ?, NULL)",
            (
                identifier,
                self.workspace,
                kind,
                content,
                content_hash,
                source,
                ",".join(tags),
                max(0.0, min(1.0, confidence)),
                now,
                now,
                expires_at,
                layer,
                scope,
                session_id,
                importance,
                now,
            ),
        )
        if self.fts_enabled:
            connection.execute(
                "INSERT INTO memories_fts (id, workspace, content, kind) "
                "VALUES (?, ?, ?, ?)",
                (identifier, self.workspace, content, kind),
            )
        vector = self.embedder.embed([content])[0]
        connection.execute(
            "INSERT INTO memory_embeddings "
            "(memory_id, workspace, model, dim, vector) VALUES (?, ?, ?, ?, ?)",
            (
                identifier,
                self.workspace,
                self.embedder.name,
                len(vector),
                array.array("f", vector).tobytes(),
            ),
        )
        return identifier

    def get(self, memory_id: str) -> MemoryRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ? AND workspace = ?",
                (memory_id, self.workspace),
            ).fetchone()
        return _row_to_record(row) if row else None

    def revise(
        self,
        memory_id: str,
        content: str,
        *,
        tags: tuple[str, ...] | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        source: str | None = None,
    ) -> tuple[MemoryRecord | None, bool]:
        """Create a new revision and close the previous validity interval."""

        normalized = " ".join(content.split())
        if len(normalized) < 3:
            raise ValueError("memory content is too short")
        now = time.time()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM memories WHERE id = ? AND workspace = ?",
                (memory_id, self.workspace),
            ).fetchone()
            if row is None:
                return None, False
            old = _row_to_record(row)
            new_hash = hashlib.sha256(normalized.lower().encode("utf-8")).hexdigest()
            if new_hash == row["content_hash"]:
                connection.execute(
                    "UPDATE memories SET confidence = ?, importance = ?, tags = ?, "
                    "source = ?, updated_at = ? WHERE id = ?",
                    (
                        old.confidence if confidence is None else max(0.0, min(1.0, confidence)),
                        old.importance if importance is None else max(0.0, min(1.0, importance)),
                        ",".join(old.tags if tags is None else tags),
                        old.source if source is None else source,
                        now,
                        memory_id,
                    ),
                )
                updated = connection.execute(
                    "SELECT * FROM memories WHERE id = ?", (memory_id,)
                ).fetchone()
                return _row_to_record(updated), False

            other = connection.execute(
                "SELECT * FROM memories WHERE workspace = ? AND content_hash = ? "
                "AND superseded_by IS NULL AND id != ?",
                (self.workspace, new_hash, memory_id),
            ).fetchone()
            if other is not None:
                connection.execute(
                    "UPDATE memories SET superseded_by = ?, valid_to = ?, "
                    "layer = 'archive', updated_at = ? WHERE id = ?",
                    (other["id"], now, now, memory_id),
                )
                connection.execute(
                    "UPDATE memories SET confidence = ?, updated_at = ? WHERE id = ?",
                    (max(float(other["confidence"]), confidence or 0.0), now, other["id"]),
                )
                refreshed = connection.execute(
                    "SELECT * FROM memories WHERE id = ?", (other["id"],)
                ).fetchone()
                return _row_to_record(refreshed), False

            new_layer = old.effective_layer()
            if new_layer == "archive":
                new_layer = default_layer(old.kind, old.scope)
            identifier = self._insert(
                connection,
                content=normalized,
                content_hash=new_hash,
                kind=old.kind,
                layer=new_layer,
                scope=old.scope,
                session_id=old.session_id,
                source=old.source if source is None else source,
                tags=old.tags if tags is None else tags,
                confidence=old.confidence if confidence is None else confidence,
                importance=old.importance if importance is None else importance,
                expires_at=old.expires_at,
                now=now,
            )
            connection.execute(
                "UPDATE memories SET superseded_by = ?, valid_to = ?, "
                "layer = 'archive', updated_at = ? WHERE id = ?",
                (identifier, now, now, memory_id),
            )
            new_row = connection.execute(
                "SELECT * FROM memories WHERE id = ?", (identifier,)
            ).fetchone()
        return _row_to_record(new_row), True

    def search(
        self,
        query: str,
        *,
        k: int = 6,
        kinds: tuple[str, ...] | None = None,
        as_of: str | float | int | None = None,
        layer: str | None = None,
        session_id: str | None = None,
        track_access: bool = True,
    ) -> list[MemoryHit]:
        query = query.strip()
        if not query:
            return []
        temporal_time: float | None = None
        search_text = query
        if as_of is not None:
            from ..index.temporal import resolve_context

            context = resolve_context(query, as_of=as_of)
            temporal_time = context.query_time
            search_text = context.cleaned_text or query
        lexical = self._search_lexical(search_text, limit=40)
        vector = self._search_vectors(self.embedder.embed([search_text])[0], limit=40)
        scores = rrf_fuse([lexical, vector])
        if not scores:
            return []
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)[
            : max(k * 4, 20)
        ]
        ids = [identifier for identifier, _ in ordered]
        records = self._records_map(
            ids,
            kinds=kinds,
            layer=layer,
            session_id=session_id,
            as_of=temporal_time,
        )
        now = time.time()
        scored: list[tuple[float, MemoryRecord, tuple[str, ...], bool]] = []
        for identifier, fused in ordered:
            record = records.get(identifier)
            if record is None:
                continue
            age = max(0.0, now - max(record.updated_at, record.created_at))
            recency = math.exp(-age / _RECENCY_HALF_LIFE)
            final = (
                fused
                * (0.85 + 0.15 * record.importance)
                * (0.9 + 0.1 * record.confidence)
                * (0.9 + 0.1 * recency)
            )
            sources: list[str] = []
            if identifier in lexical:
                sources.append("bm25")
            if identifier in vector:
                sources.append("vector")
            historical = bool(record.superseded_by) or (
                record.valid_to is not None and record.valid_to <= now
            )
            scored.append((final, record, tuple(sources), historical))
        scored.sort(key=lambda item: item[0], reverse=True)
        hits = [
            MemoryHit(record=record, score=score, sources=sources, historical=historical)
            for score, record, sources, historical in scored[:k]
        ]
        if track_access and temporal_time is None and hits:
            self._touch([hit.record.id for hit in hits], now=now)
        return hits

    def list(
        self,
        *,
        kind: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
        layer: str | None = None,
        include_superseded: bool = False,
        session_id: str | None = None,
    ) -> list[MemoryRecord]:
        clause = "workspace = ?"
        params: list[object] = [self.workspace]
        if not include_superseded:
            clause += " AND superseded_by IS NULL"
        if layer:
            clause += " AND layer = ?"
            params.append(layer)
        else:
            clause += " AND layer != 'archive'"
        clause += " AND (scope = 'workspace' OR (scope = 'session' AND session_id = ?))"
        params.append(session_id if session_id is not None else self.session_id)
        if kind:
            clause += " AND kind = ?"
            params.append(kind)
        if not include_expired:
            clause += " AND (expires_at IS NULL OR expires_at > ?)"
            params.append(time.time())
        params.append(limit)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM memories WHERE {clause} "
                "ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_record(row) for row in rows]

    def forget(self, memory_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM memories WHERE id = ? AND workspace = ?",
                (memory_id, self.workspace),
            ).fetchone()
            if not row:
                return False
            connection.execute(
                "DELETE FROM memories WHERE id = ? AND workspace = ?",
                (memory_id, self.workspace),
            )
            connection.execute(
                "DELETE FROM memory_embeddings WHERE memory_id = ?", (memory_id,)
            )
            if self.fts_enabled:
                connection.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
        return True

    def supersede(self, old_id: str, new_id: str) -> bool:
        now = time.time()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE memories SET superseded_by = ?, updated_at = ?, "
                "valid_to = ?, layer = 'archive' "
                "WHERE id = ? AND workspace = ?",
                (new_id, now, now, old_id, self.workspace),
            )
            changed = cursor.rowcount
        return bool(changed)

    def gc(self, *, max_age_days: float = 180.0, now: float | None = None) -> int:
        """Delete expired, superseded and stale low-confidence memories."""

        current = now if now is not None else time.time()
        stale_before = current - max_age_days * 86_400
        low_confidence_before = current - 30 * 86_400
        archive_before = current - 365 * 86_400
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT id FROM memories WHERE workspace = ? AND ("
                "(expires_at IS NOT NULL AND expires_at <= ?) OR "
                "(superseded_by IS NOT NULL AND updated_at <= ?) OR "
                "(confidence < 0.25 AND updated_at <= ?) OR "
                "(layer = 'archive' AND updated_at <= ?))",
                (
                    self.workspace,
                    current,
                    stale_before,
                    low_confidence_before,
                    archive_before,
                ),
            ).fetchall()
        for row in rows:
            self.forget(row["id"])
        return len(rows)

    def consolidate(self, *, now: float | None = None) -> dict[str, int]:
        """Promote, merge and decay memories across the hierarchy."""

        current = now if now is not None else time.time()
        promoted = merged = archived = 0
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE workspace = ? "
                "AND superseded_by IS NULL AND layer != 'archive'",
                (self.workspace,),
            ).fetchall()
        records = [_row_to_record(row) for row in rows]

        # Working memory proves its value through repeated access, then
        # graduates into the durable workspace store.
        for record in records:
            if (
                record.scope == "session"
                and record.confidence >= 0.7
                and record.access_count >= 2
            ):
                with self._connect() as connection:
                    connection.execute(
                        "UPDATE memories SET scope = 'workspace', session_id = '', "
                        "layer = ?, updated_at = ? WHERE id = ? AND workspace = ?",
                        (
                            default_layer(record.kind, "workspace"),
                            current,
                            record.id,
                            self.workspace,
                        ),
                    )
                promoted += 1

        # Near-duplicates are merged into the strongest surviving record.
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE workspace = ? "
                "AND superseded_by IS NULL AND layer != 'archive'",
                (self.workspace,),
            ).fetchall()
        active = [_row_to_record(row) for row in rows]
        by_kind: dict[str, list[MemoryRecord]] = {}
        for record in active:
            by_kind.setdefault(record.kind, []).append(record)
        for kind_records in by_kind.values():
            kind_records.sort(
                key=lambda item: (
                    item.scope == "workspace",
                    item.confidence,
                    item.importance,
                    item.access_count,
                    item.updated_at,
                ),
                reverse=True,
            )
            kept: list[MemoryRecord] = []
            for record in kind_records:
                tokens = _tokens(record.content)
                match = next(
                    (
                        keeper
                        for keeper in kept
                        if tokens
                        and _jaccard(tokens, _tokens(keeper.content)) >= 0.9
                    ),
                    None,
                )
                if match is None:
                    kept.append(record)
                    continue
                with self._connect() as connection:
                    tags = sorted(set(match.tags) | set(record.tags))
                    connection.execute(
                        "UPDATE memories SET confidence = ?, importance = ?, "
                        "access_count = ?, tags = ?, updated_at = ? WHERE id = ?",
                        (
                            max(match.confidence, record.confidence),
                            max(match.importance, record.importance),
                            match.access_count + record.access_count,
                            ",".join(tags),
                            current,
                            match.id,
                        ),
                    )
                self.supersede(record.id, match.id)
                merged += 1

        # Stale episodic records decay out of active recall.
        stale_before = current - 180 * 86_400
        with self._connect() as connection:
            stale = connection.execute(
                "SELECT id FROM memories WHERE workspace = ? AND layer = 'episodic' "
                "AND superseded_by IS NULL AND access_count = 0 AND confidence < 0.6 "
                "AND updated_at <= ?",
                (self.workspace, stale_before),
            ).fetchall()
            for row in stale:
                connection.execute(
                    "UPDATE memories SET layer = 'archive', updated_at = ? WHERE id = ?",
                    (current, row["id"]),
                )
        archived += len(stale)
        return {"promoted": promoted, "merged": merged, "archived": archived}

    def stats(self) -> dict[str, object]:
        with self._connect() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM memories WHERE workspace = ?", (self.workspace,)
            ).fetchone()[0]
            active = connection.execute(
                "SELECT COUNT(*) FROM memories WHERE workspace = ? "
                "AND superseded_by IS NULL AND layer != 'archive' "
                "AND (expires_at IS NULL OR expires_at > ?)",
                (self.workspace, time.time()),
            ).fetchone()[0]
            layer_counts = {
                layer: 0 for layer in MEMORY_LAYERS
            }
            for row in connection.execute(
                "SELECT layer, COUNT(*) AS count FROM memories WHERE workspace = ? "
                "GROUP BY layer",
                (self.workspace,),
            ):
                layer = row["layer"] or "semantic"
                layer_counts[layer] = layer_counts.get(layer, 0) + int(row["count"])
            sessions = connection.execute(
                "SELECT COUNT(DISTINCT session_id) FROM memories "
                "WHERE workspace = ? AND scope = 'session' AND session_id != ''",
                (self.workspace,),
            ).fetchone()[0]
        return {
            "path": str(self.path),
            "workspace": self.workspace,
            "total": total,
            "active": active,
            "archived": layer_counts.get("archive", 0),
            "layers": layer_counts,
            "sessions": sessions,
            "embedder": self.embedder.name,
        }

    def clear(self) -> None:
        with self._connect() as connection:
            ids = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM memories WHERE workspace = ?", (self.workspace,)
                )
            ]
        for memory_id in ids:
            self.forget(memory_id)

    def _touch(self, ids: list[str], *, now: float) -> None:
        if not ids:
            return
        placeholders = ",".join("?" for _ in ids)
        try:
            with self._connect() as connection:
                connection.execute(
                    f"UPDATE memories SET access_count = access_count + 1, "
                    f"last_accessed = ? WHERE workspace = ? AND id IN ({placeholders})",
                    (now, self.workspace, *ids),
                )
        except sqlite3.Error:
            # Access evidence must never break retrieval.
            pass

    def _search_lexical(self, query: str, limit: int) -> list[str]:
        if not self.fts_enabled:
            return self._search_like(query, limit)
        match = _fts_query(query)
        if not match:
            return []
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id FROM memories_fts "
                    "WHERE memories_fts MATCH ? AND workspace = ? "
                    "ORDER BY bm25(memories_fts) LIMIT ?",
                    (match, self.workspace, limit),
                ).fetchall()
            return [row["id"] for row in rows]
        except sqlite3.OperationalError:
            return self._search_like(query, limit)

    def _search_like(self, query: str, limit: int) -> list[str]:
        terms = _QUERY_TOKEN.findall(query.lower())
        if not terms:
            return []
        clause = " AND ".join("lower(content) LIKE ?" for _ in terms)
        params = [f"%{term}%" for term in terms]
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT id FROM memories WHERE workspace = ? AND {clause} LIMIT ?",
                [self.workspace, *params, limit],
            ).fetchall()
        return [row["id"] for row in rows]

    def _search_vectors(self, vector: list[float], limit: int) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT memory_id, vector FROM memory_embeddings "
                "WHERE workspace = ? AND model = ?",
                (self.workspace, self.embedder.name),
            ).fetchall()
        scored: list[tuple[float, str]] = []
        for row in rows:
            stored = array.array("f")
            stored.frombytes(row["vector"])
            if len(stored) != len(vector):
                continue
            score = sum(left * right for left, right in zip(stored, vector, strict=False))
            scored.append((score, row["memory_id"]))
        return [item[1] for item in heapq.nlargest(limit, scored)]

    def _records_map(
        self,
        ids: list[str],
        *,
        kinds: tuple[str, ...] | None,
        layer: str | None = None,
        session_id: str | None = None,
        as_of: float | None = None,
    ) -> dict[str, MemoryRecord]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        clause = f"workspace = ? AND id IN ({placeholders})"
        params: list[object] = [self.workspace, *ids]
        if as_of is not None:
            clause += " AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)"
            params.extend([as_of, as_of])
        elif layer == "archive":
            clause += " AND layer = 'archive'"
        else:
            clause += " AND superseded_by IS NULL AND layer != 'archive'"
        clause += " AND (expires_at IS NULL OR expires_at > ?)"
        params.append(time.time())
        clause += " AND (scope = 'workspace' OR (scope = 'session' AND session_id = ?))"
        params.append(session_id if session_id is not None else self.session_id)
        if kinds:
            clause += f" AND kind IN ({','.join('?' for _ in kinds)})"
            params.extend(kinds)
        if layer:
            clause += " AND layer = ?"
            params.append(layer)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM memories WHERE {clause}", params
            ).fetchall()
        return {row["id"]: _row_to_record(row) for row in rows}


def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
    tags = tuple(item for item in (row["tags"] or "").split(",") if item)
    scope = row["scope"] or "workspace"
    valid_from = float(row["valid_from"] or row["created_at"] or 0.0)
    return MemoryRecord(
        id=row["id"],
        kind=row["kind"],
        content=row["content"],
        source=row["source"],
        tags=tags,
        confidence=float(row["confidence"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
        expires_at=row["expires_at"],
        superseded_by=row["superseded_by"],
        layer=row["layer"] or default_layer(row["kind"], scope),
        scope=scope,
        session_id=row["session_id"] or "",
        importance=float(row["importance"] if row["importance"] is not None else 0.5),
        access_count=int(row["access_count"] or 0),
        last_accessed=float(row["last_accessed"] or 0.0),
        valid_from=valid_from,
        valid_to=row["valid_to"],
    )


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _QUERY_TOKEN.findall(text) if len(token) > 1}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _fts_query(query: str) -> str:
    tokens: list[str] = []
    for token in _QUERY_TOKEN.findall(query):
        if len(token) < 2 and not token.isdigit():
            continue
        tokens.append(token.replace('"', ""))
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"*' for token in tokens[:32])
