"""Read and write the agent's hierarchical long-term memory."""

from __future__ import annotations

from ..memory.models import MEMORY_KINDS, MEMORY_LAYERS
from ..memory.store import MemoryStore
from .base import Tool


class SearchMemoryTool(Tool):
    name = "search_memory"
    description = (
        "Search long-term memory for prior decisions, conventions, errors, "
        "lessons and user preferences. Supports layer filters and as-of "
        "queries for historical beliefs."
    )
    risk = "read"
    parallel_safe = True
    timeout_s = 30.0
    parameters = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to recall"},
            "k": {"type": "integer", "description": "Maximum memories (default 6)"},
            "kind": {
                "type": "string",
                "enum": list(MEMORY_KINDS),
                "description": "Optional memory kind filter",
            },
            "layer": {
                "type": "string",
                "enum": list(MEMORY_LAYERS),
                "description": "Optional cognitive layer filter",
            },
            "as_of": {
                "type": "string",
                "description": "Recall what was believed at a date, e.g. 2024-03-01",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def execute(
        self,
        query: str,
        k: int = 6,
        kind: str | None = None,
        layer: str | None = None,
        as_of: str | None = None,
    ) -> str:
        hits = self.store.search(
            query,
            k=max(1, min(int(k), 20)),
            kinds=(kind,) if kind else None,
            layer=layer,
            as_of=as_of or None,
        )
        if not hits:
            return "No relevant memories found."
        lines = []
        for hit in hits:
            record = hit.record
            source = f" source={record.source}" if record.source else ""
            historical = " historical=yes" if hit.historical else ""
            lines.append(
                f"- [layer={record.effective_layer()}, kind={record.kind}] "
                f"id={record.id} confidence={record.confidence:.2f}"
                f"{source}{historical}: {record.content}"
            )
        return "\n".join(lines)


class UpdateMemoryTool(Tool):
    name = "update_memory"
    description = (
        "Add, revise, list, forget, consolidate or garbage-collect long-term "
        "memories. Use add for durable decisions, conventions, preferences and "
        "lessons; use update to create a new revision of an existing memory."
    )
    risk = "write"
    parallel_safe = False
    timeout_s = 30.0
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "add",
                    "update",
                    "list",
                    "forget",
                    "gc",
                    "consolidate",
                    "stats",
                ],
            },
            "content": {
                "type": "string",
                "description": "Memory text for action=add or action=update",
            },
            "kind": {
                "type": "string",
                "enum": list(MEMORY_KINDS),
                "description": "Memory kind for action=add/list",
            },
            "layer": {
                "type": "string",
                "enum": list(MEMORY_LAYERS),
                "description": "Cognitive layer for action=add/list",
            },
            "scope": {
                "type": "string",
                "enum": ["workspace", "session"],
                "description": "Workspace-durable or session-working memory",
            },
            "source": {"type": "string", "description": "Provenance for action=add"},
            "confidence": {
                "type": "number",
                "description": "Confidence between 0 and 1 (default 0.5)",
            },
            "importance": {
                "type": "number",
                "description": "Salience between 0 and 1",
            },
            "ttl_days": {
                "type": "number",
                "description": "Optional expiry in days",
            },
            "memory_id": {
                "type": "string",
                "description": "Id for action=update/forget",
            },
            "limit": {"type": "integer", "description": "Limit for action=list"},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def execute(
        self,
        action: str,
        content: str | None = None,
        kind: str | None = None,
        source: str = "",
        confidence: float | None = None,
        ttl_days: float | None = None,
        memory_id: str | None = None,
        limit: int = 20,
        layer: str | None = None,
        scope: str = "workspace",
        importance: float | None = None,
    ) -> str:
        if action == "add":
            if not content:
                return "Error: action=add requires content"
            record, created = self.store.add(
                content,
                kind=kind or "fact",
                source=source,
                confidence=0.5 if confidence is None else max(0.0, min(1.0, confidence)),
                ttl_days=ttl_days,
                layer=layer,
                scope=scope,
                importance=importance,
            )
            verb = "Added" if created else "Updated"
            return (
                f"{verb} memory {record.id} "
                f"[layer={record.effective_layer()}, kind={record.kind}]."
            )
        if action == "update":
            if not memory_id:
                return "Error: action=update requires memory_id"
            if not content:
                return "Error: action=update requires content"
            record, revision = self.store.revise(
                memory_id,
                content,
                confidence=confidence,
                importance=importance,
                source=source or None,
            )
            if record is None:
                return "Memory not found."
            if revision:
                return f"Revised memory {memory_id} as {record.id}."
            return f"Memory {record.id} had no content change; metadata updated."
        if action == "list":
            records = self.store.list(
                kind=kind,
                limit=max(1, min(int(limit), 100)),
                layer=layer,
            )
            if not records:
                return "Memory is empty."
            return "\n".join(
                f"- id={record.id} [layer={record.effective_layer()}, "
                f"kind={record.kind}] confidence={record.confidence:.2f}: "
                f"{record.content}"
                for record in records
            )
        if action == "forget":
            if not memory_id:
                return "Error: action=forget requires memory_id"
            return "Forgotten." if self.store.forget(memory_id) else "Memory not found."
        if action == "gc":
            return f"Garbage-collected {self.store.gc()} memories."
        if action == "consolidate":
            result = self.store.consolidate()
            return (
                "Consolidated memory: "
                f"promoted={result['promoted']}, merged={result['merged']}, "
                f"archived={result['archived']}."
            )
        if action == "stats":
            stats = self.store.stats()
            layers = ", ".join(
                f"{name}={count}" for name, count in stats["layers"].items()
            )
            return (
                f"Memories: {stats['active']} active / {stats['total']} total "
                f"({stats['embedder']}, {stats['path']}); layers: {layers}"
            )
        return f"Error: unknown action '{action}'"
