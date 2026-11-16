"""SQLite-backed chunk and embedding store for code retrieval.

Besides the live index, the store can keep the revisions of a chunk that were
replaced by a newer file version.  Each revision carries its effective
interval ``[valid_from, valid_to)`` so a query can ask for "the code as it was
at date X" instead of only the working tree (see :mod:`castorcoder.index.temporal`).
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import heapq
import re
import sqlite3
import time
from pathlib import Path

from .chunker import Chunk
from .embedder import Embedder

_QUERY_TOKEN = re.compile(r"[A-Za-z0-9_]+|[一-鿿]+")
_FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5("
    "id UNINDEXED, workspace UNINDEXED, content, symbol, path)"
)
_VERSIONS_FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_versions_fts USING fts5("
    "id UNINDEXED, workspace UNINDEXED, content, symbol, path)"
)
_TEMPORAL_COLUMNS = (("valid_from", "REAL"), ("valid_to", "REAL"))


class CodeStore:
    """Persist chunks, lexical index and vectors in one portable database."""

    def __init__(
        self,
        path: str | Path,
        workspace: str,
        embedder: Embedder,
    ) -> None:
        self.path = Path(path)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            ws_hash = hashlib.md5(workspace.encode("utf-8")).hexdigest()[:10]
            self.path = Path.home() / ".castorcoder" / "workspaces" / ws_hash / "index.db"
            with contextlib.suppress(OSError):
                self.path.parent.mkdir(parents=True, exist_ok=True)
        self.workspace = workspace
        self.embedder = embedder
        self.fts_enabled = True
        self.versions_fts_enabled = True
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
                CREATE TABLE IF NOT EXISTS files (
                    workspace TEXT NOT NULL,
                    path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (workspace, path)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'text',
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_workspace_path
                    ON chunks(workspace, path);
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_embeddings_workspace_model
                    ON embeddings(workspace, model);
                CREATE TABLE IF NOT EXISTS chunk_versions (
                    id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    path TEXT NOT NULL,
                    symbol TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'text',
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    valid_from REAL NOT NULL,
                    valid_to REAL NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    dim INTEGER NOT NULL DEFAULT 0,
                    vector BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_versions_workspace_path
                    ON chunk_versions(workspace, path);
                CREATE INDEX IF NOT EXISTS idx_versions_interval
                    ON chunk_versions(workspace, valid_from, valid_to);
                """
            )
            # Databases created before temporal retrieval lack the interval
            # columns; add them in place instead of forcing a rebuild.
            for column, declaration in _TEMPORAL_COLUMNS:
                self._ensure_column(connection, "chunks", column, declaration)
            try:
                connection.execute(_FTS_SCHEMA)
            except sqlite3.OperationalError:
                self.fts_enabled = False
            try:
                connection.execute(_VERSIONS_FTS_SCHEMA)
            except sqlite3.OperationalError:
                self.versions_fts_enabled = False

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

    def known_file_hashes(self) -> dict[str, str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT path, file_hash FROM files WHERE workspace = ?",
                (self.workspace,),
            ).fetchall()
        return {row["path"]: row["file_hash"] for row in rows}

    def replace_file(
        self,
        rel_path: str,
        file_hash: str,
        chunks: list[Chunk],
        *,
        valid_from: float | None = None,
        keep_history: bool = True,
    ) -> None:
        now = time.time()
        start = float(valid_from) if valid_from is not None else now
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE workspace = ? AND path = ?",
                (self.workspace, rel_path),
            ).fetchall()
            # Only chunks that changed need a revision row; unchanged chunks
            # keep their id and would otherwise duplicate history on every edit.
            new_ids = {self._chunk_id(chunk) for chunk in chunks}
            if keep_history and rows:
                self._archive_rows(
                    connection,
                    [row for row in rows if row["id"] not in new_ids],
                    valid_to=start,
                )
            self._delete_ids(connection, [row["id"] for row in rows])
            connection.execute(
                "DELETE FROM chunks WHERE workspace = ? AND path = ?",
                (self.workspace, rel_path),
            )
            for chunk in chunks:
                chunk_id = self._chunk_id(chunk)
                content_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
                connection.execute(
                    "INSERT OR REPLACE INTO chunks "
                    "(id, workspace, path, symbol, kind, start_line, end_line, "
                    "content, content_hash, updated_at, valid_from, valid_to) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        chunk_id,
                        self.workspace,
                        chunk.path,
                        chunk.symbol,
                        chunk.kind,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                        content_hash,
                        now,
                        start,
                    ),
                )
                if self.fts_enabled:
                    connection.execute(
                        "INSERT INTO chunks_fts (id, workspace, content, symbol, path) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            chunk_id,
                            self.workspace,
                            chunk.content,
                            chunk.symbol,
                            chunk.path,
                        ),
                    )
            if chunks:
                vectors = self.embedder.embed([chunk.content for chunk in chunks])
                for chunk, vector in zip(chunks, vectors, strict=False):
                    chunk_id = self._chunk_id(chunk)
                    connection.execute(
                        "INSERT OR REPLACE INTO embeddings "
                        "(chunk_id, workspace, model, dim, vector) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            chunk_id,
                            self.workspace,
                            self.embedder.name,
                            len(vector),
                            array.array("f", vector).tobytes(),
                        ),
                    )
            connection.execute(
                "INSERT OR REPLACE INTO files (workspace, path, file_hash, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (self.workspace, rel_path, file_hash, now),
            )

    def delete_file(
        self,
        rel_path: str,
        *,
        keep_history: bool = True,
        valid_to: float | None = None,
    ) -> None:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE workspace = ? AND path = ?",
                (self.workspace, rel_path),
            ).fetchall()
            if keep_history and rows:
                self._archive_rows(
                    connection,
                    rows,
                    valid_to=float(valid_to) if valid_to is not None else time.time(),
                )
            self._delete_ids(connection, [row["id"] for row in rows])
            connection.execute(
                "DELETE FROM chunks WHERE workspace = ? AND path = ?",
                (self.workspace, rel_path),
            )
            connection.execute(
                "DELETE FROM files WHERE workspace = ? AND path = ?",
                (self.workspace, rel_path),
            )

    def _archive_rows(
        self,
        connection: sqlite3.Connection,
        rows: list[sqlite3.Row],
        *,
        valid_to: float,
    ) -> int:
        """Copy replaced chunks into the revision table with a closed interval."""

        archived = 0
        for row in rows:
            valid_from = row["valid_from"]
            if valid_from is None:
                valid_from = float(row["updated_at"])
            valid_from = float(valid_from)
            if valid_to <= valid_from:
                # A forced rebuild with an unchanged mtime carries no useful
                # interval; do not pollute the history with zero-length rows.
                continue
            material = f"{self.workspace}|{row['id']}|{valid_from:.6f}|{valid_to:.6f}"
            version_id = "v:" + hashlib.sha1(material.encode("utf-8")).hexdigest()[:24]
            embedding = connection.execute(
                "SELECT model, dim, vector FROM embeddings WHERE chunk_id = ?",
                (row["id"],),
            ).fetchone()
            if self.versions_fts_enabled:
                connection.execute(
                    "DELETE FROM chunk_versions_fts WHERE id = ?", (version_id,)
                )
            connection.execute(
                "INSERT OR REPLACE INTO chunk_versions "
                "(id, workspace, path, symbol, kind, start_line, end_line, content, "
                "valid_from, valid_to, model, dim, vector) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    version_id,
                    self.workspace,
                    row["path"],
                    row["symbol"],
                    row["kind"],
                    row["start_line"],
                    row["end_line"],
                    row["content"],
                    valid_from,
                    valid_to,
                    embedding["model"] if embedding else "",
                    int(embedding["dim"]) if embedding else 0,
                    embedding["vector"] if embedding else None,
                ),
            )
            if self.versions_fts_enabled:
                connection.execute(
                    "INSERT INTO chunk_versions_fts (id, workspace, content, symbol, path) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        version_id,
                        self.workspace,
                        row["content"],
                        row["symbol"],
                        row["path"],
                    ),
                )
            archived += 1
        return archived

    def _delete_ids(self, connection: sqlite3.Connection, ids: list[str]) -> None:
        if not ids:
            return
        connection.executemany(
            "DELETE FROM embeddings WHERE chunk_id = ?", [(item,) for item in ids]
        )
        if self.fts_enabled:
            connection.executemany(
                "DELETE FROM chunks_fts WHERE id = ?", [(item,) for item in ids]
            )

    def search_lexical(self, query: str, limit: int = 50) -> list[str]:
        if not self.fts_enabled:
            return self._search_like(query, limit)
        match = self._fts_query(query)
        if not match:
            return []
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT id FROM chunks_fts "
                    "WHERE chunks_fts MATCH ? AND workspace = ? "
                    "ORDER BY bm25(chunks_fts) LIMIT ?",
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
                f"SELECT id FROM chunks WHERE workspace = ? AND {clause} LIMIT ?",
                [self.workspace, *params, limit],
            ).fetchall()
        return [row["id"] for row in rows]

    def search_versions_lexical(
        self, query: str, *, as_of: float, limit: int = 50
    ) -> list[str]:
        """Lexical search over revisions valid at ``as_of``."""

        if self.versions_fts_enabled:
            match = self._fts_query(query)
            if match:
                try:
                    with self._connect() as connection:
                        rows = connection.execute(
                            "SELECT chunk_versions.id AS id FROM chunk_versions_fts "
                            "JOIN chunk_versions "
                            "ON chunk_versions.id = chunk_versions_fts.id "
                            "WHERE chunk_versions_fts MATCH ? "
                            "AND chunk_versions.workspace = ? "
                            "AND chunk_versions.valid_from <= ? "
                            "AND chunk_versions.valid_to > ? "
                            "ORDER BY bm25(chunk_versions_fts) LIMIT ?",
                            (match, self.workspace, as_of, as_of, limit),
                        ).fetchall()
                    return [f"v:{row['id']}" for row in rows]
                except sqlite3.OperationalError:
                    pass
        terms = _QUERY_TOKEN.findall(query.lower())
        if not terms:
            return []
        clause = " AND ".join("lower(content) LIKE ?" for _ in terms)
        params = [f"%{term}%" for term in terms]
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT id FROM chunk_versions WHERE workspace = ? "
                f"AND valid_from <= ? AND valid_to > ? AND {clause} LIMIT ?",
                [self.workspace, as_of, as_of, *params, limit],
            ).fetchall()
        return [f"v:{row['id']}" for row in rows]

    def search_vectors(self, vector: list[float], limit: int = 50) -> list[str]:
        if not vector:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT chunk_id, vector FROM embeddings "
                "WHERE workspace = ? AND model = ?",
                (self.workspace, self.embedder.name),
            ).fetchall()
        return _top_vector_ids(
            rows,
            vector,
            limit,
            id_column="chunk_id",
        )

    def search_versions_vectors(
        self, vector: list[float], *, as_of: float, limit: int = 50
    ) -> list[str]:
        if not vector:
            return []
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, vector FROM chunk_versions "
                "WHERE workspace = ? AND model = ? "
                "AND valid_from <= ? AND valid_to > ?",
                (self.workspace, self.embedder.name, as_of, as_of),
            ).fetchall()
        return [
            f"v:{identifier}"
            for identifier in _top_vector_ids(rows, vector, limit, id_column="id")
        ]

    def get_chunks(self, ids: list[str]) -> list[Chunk]:
        by_id = self.get_chunk_map(ids)
        return [by_id[item] for item in ids if item in by_id]

    def get_chunk_map(self, ids: list[str]) -> dict[str, Chunk]:
        if not ids:
            return {}
        current_ids = [item for item in ids if not item.startswith("v:")]
        version_ids = [item[2:] for item in ids if item.startswith("v:")]
        found: dict[str, Chunk] = {}
        with self._connect() as connection:
            if current_ids:
                placeholders = ",".join("?" for _ in current_ids)
                rows = connection.execute(
                    f"SELECT * FROM chunks WHERE id IN ({placeholders})",
                    current_ids,
                ).fetchall()
                for row in rows:
                    found[row["id"]] = _row_to_chunk(row)
            if version_ids:
                placeholders = ",".join("?" for _ in version_ids)
                rows = connection.execute(
                    f"SELECT * FROM chunk_versions WHERE id IN ({placeholders})",
                    version_ids,
                ).fetchall()
                for row in rows:
                    found[f"v:{row['id']}"] = _row_to_chunk(row, historical=True)
        return found

    def prune_versions(self, days: float, *, now: float | None = None) -> int:
        """Drop revisions whose validity ended more than ``days`` ago.

        ``days <= 0`` keeps history forever, which is the default.
        """

        if days <= 0:
            return 0
        cutoff = (now if now is not None else time.time()) - days * 86_400
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM chunk_versions WHERE workspace = ? AND valid_to <= ?",
                (self.workspace, cutoff),
            ).fetchall()
            ids = [row["id"] for row in rows]
            if not ids:
                return 0
            connection.executemany(
                "DELETE FROM chunk_versions WHERE id = ?", [(item,) for item in ids]
            )
            if self.versions_fts_enabled:
                connection.executemany(
                    "DELETE FROM chunk_versions_fts WHERE id = ?",
                    [(item,) for item in ids],
                )
        return len(ids)

    def stats(self) -> dict[str, object]:
        with self._connect() as connection:
            files = connection.execute(
                "SELECT COUNT(*) FROM files WHERE workspace = ?", (self.workspace,)
            ).fetchone()[0]
            chunks = connection.execute(
                "SELECT COUNT(*) FROM chunks WHERE workspace = ?", (self.workspace,)
            ).fetchone()[0]
            vectors = connection.execute(
                "SELECT COUNT(*) FROM embeddings WHERE workspace = ?", (self.workspace,)
            ).fetchone()[0]
            versions = connection.execute(
                "SELECT COUNT(*) FROM chunk_versions WHERE workspace = ?",
                (self.workspace,),
            ).fetchone()[0]
        return {
            "path": str(self.path),
            "files": files,
            "chunks": chunks,
            "vectors": vectors,
            "versions": versions,
            "fts": self.fts_enabled,
            "embedder": self.embedder.name,
        }

    def clear(self) -> None:
        with self._connect() as connection:
            ids = [
                row["id"]
                for row in connection.execute(
                    "SELECT id FROM chunks WHERE workspace = ?", (self.workspace,)
                )
            ]
            self._delete_ids(connection, ids)
            connection.execute("DELETE FROM chunks WHERE workspace = ?", (self.workspace,))
            connection.execute("DELETE FROM files WHERE workspace = ?", (self.workspace,))
            connection.execute(
                "DELETE FROM chunk_versions WHERE workspace = ?", (self.workspace,)
            )
            if self.versions_fts_enabled:
                connection.execute(
                    "DELETE FROM chunk_versions_fts WHERE workspace = ?",
                    (self.workspace,),
                )

    def _chunk_id(self, chunk: Chunk) -> str:
        material = (
            f"{self.workspace}|{chunk.path}|{chunk.start_line}|{chunk.end_line}|"
            f"{chunk.symbol}|{hashlib.sha256(chunk.content.encode('utf-8')).hexdigest()}"
        )
        return hashlib.sha1(material.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _fts_query(query: str) -> str:
        tokens = []
        for token in _QUERY_TOKEN.findall(query):
            if len(token) < 2 and not token.isdigit():
                continue
            tokens.append(token.replace('"', ""))
        if not tokens:
            return ""
        return " OR ".join(f'"{token}"*' for token in tokens[:32])


def _top_vector_ids(
    rows: list[sqlite3.Row],
    vector: list[float],
    limit: int,
    *,
    id_column: str,
) -> list[str]:
    scored: list[tuple[float, str]] = []
    for row in rows:
        if not row["vector"]:
            continue
        stored = array.array("f")
        stored.frombytes(row["vector"])
        if len(stored) != len(vector):
            continue
        score = sum(left * right for left, right in zip(stored, vector, strict=False))
        scored.append((score, row[id_column]))
    return [item[1] for item in heapq.nlargest(limit, scored)]


def _row_to_chunk(row: sqlite3.Row, *, historical: bool = False) -> Chunk:
    return Chunk(
        path=row["path"],
        symbol=row["symbol"],
        kind=row["kind"],
        start_line=row["start_line"],
        end_line=row["end_line"],
        content=row["content"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        historical=historical,
    )
