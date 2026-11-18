"""Hierarchical long-term memory data model."""

from __future__ import annotations

from dataclasses import asdict, dataclass

MEMORY_KINDS = (
    "episode",
    "decision",
    "convention",
    "preference",
    "error",
    "fact",
    "lesson",
    "skill",
)

MEMORY_LAYERS = ("working", "episodic", "semantic", "procedural", "archive")

_KIND_LAYERS = {
    "episode": "episodic",
    "error": "episodic",
    "decision": "semantic",
    "convention": "semantic",
    "preference": "semantic",
    "fact": "semantic",
    "lesson": "procedural",
    "skill": "procedural",
}

DEFAULT_IMPORTANCE = {
    "preference": 0.9,
    "convention": 0.8,
    "decision": 0.7,
    "error": 0.6,
    "episode": 0.4,
    "fact": 0.5,
    "lesson": 0.65,
    "skill": 0.65,
}


def default_layer(kind: str, scope: str = "workspace") -> str:
    """Map a memory kind (and scope) onto the cognitive layer."""

    if scope == "session":
        return "working"
    return _KIND_LAYERS.get(kind, "semantic")


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    kind: str
    content: str
    source: str = ""
    tags: tuple[str, ...] = ()
    confidence: float = 0.5
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: float | None = None
    superseded_by: str | None = None
    layer: str = ""
    scope: str = "workspace"
    session_id: str = ""
    importance: float = 0.5
    access_count: int = 0
    last_accessed: float = 0.0
    valid_from: float = 0.0
    valid_to: float | None = None

    def effective_layer(self) -> str:
        return self.layer or default_layer(self.kind, self.scope)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        return data


@dataclass(frozen=True)
class MemoryHit:
    record: MemoryRecord
    score: float
    sources: tuple[str, ...]
    historical: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "record": self.record.as_dict(),
            "score": self.score,
            "sources": list(self.sources),
            "historical": self.historical,
        }
