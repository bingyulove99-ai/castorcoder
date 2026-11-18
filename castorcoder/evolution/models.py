"""Data model for the self-evolving playbook."""

from __future__ import annotations

from dataclasses import dataclass

LESSON_CATEGORIES = (
    "strategy",
    "pitfall",
    "tool_usage",
    "recovery",
    "preference",
)

LESSON_STATUSES = ("pending", "active", "retired")

CATEGORY_CAPS = {
    "strategy": 12,
    "pitfall": 10,
    "tool_usage": 10,
    "recovery": 8,
    "preference": 8,
}

MAX_ENTRIES = 40
MAX_NEW_PER_CYCLE = 3
MAX_CONTENT_CHARS = 320
MIN_CONTENT_CHARS = 20
MAX_DRAFT_EVIDENCE = 3


@dataclass(frozen=True)
class LessonCandidate:
    """A distilled insight that has not been persisted yet."""

    content: str
    category: str
    triggers: tuple[str, ...] = ()
    confidence: float = 0.6


@dataclass(frozen=True)
class Lesson:
    """A persisted playbook item with effectiveness feedback."""

    id: str
    content: str
    category: str
    triggers: tuple[str, ...] = ()
    confidence: float = 0.6
    evidence_count: int = 1
    helpful: int = 0
    harmful: int = 0
    status: str = "pending"
    source_runs: tuple[str, ...] = ()
    created_at: float = 0.0
    updated_at: float = 0.0
    skill_draft: str = ""

    def effectiveness(self) -> float:
        return (self.helpful + 1.0) / (self.helpful + self.harmful + 2.0)

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "content": self.content,
            "category": self.category,
            "triggers": list(self.triggers),
            "confidence": self.confidence,
            "evidence_count": self.evidence_count,
            "helpful": self.helpful,
            "harmful": self.harmful,
            "status": self.status,
            "source_runs": list(self.source_runs),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "skill_draft": self.skill_draft,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Lesson:
        return cls(
            id=str(data.get("id") or ""),
            content=str(data.get("content") or ""),
            category=str(data.get("category") or "strategy"),
            triggers=tuple(data.get("triggers") or ()),
            confidence=float(data.get("confidence", 0.6)),
            evidence_count=int(data.get("evidence_count", 1)),
            helpful=int(data.get("helpful", 0)),
            harmful=int(data.get("harmful", 0)),
            status=str(data.get("status") or "pending"),
            source_runs=tuple(data.get("source_runs") or ()),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
            skill_draft=str(data.get("skill_draft") or ""),
        )


@dataclass(frozen=True)
class PlaybookContext:
    text: str = ""
    ids: tuple[str, ...] = ()
    version: int = 0

    def __bool__(self) -> bool:
        return bool(self.text)


@dataclass(frozen=True)
class CurateResult:
    added: int = 0
    merged: int = 0
    promoted: int = 0
    refused: int = 0
    promoted_lessons: tuple[Lesson, ...] = ()
    refused_reasons: tuple[tuple[str, str], ...] = ()


@dataclass
class EvolutionOutcome:
    episode_recorded: bool = False
    candidates: int = 0
    proposals: int = 0
    promotions: int = 0
    retired: int = 0
    draft_paths: tuple[str, ...] = ()
    error: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "episode_recorded": self.episode_recorded,
            "candidates": self.candidates,
            "proposals": self.proposals,
            "promotions": self.promotions,
            "retired": self.retired,
            "draft_paths": list(self.draft_paths),
            "error": self.error,
        }
