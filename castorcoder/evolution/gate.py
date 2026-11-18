"""Safety gate for lessons that will be re-injected into future prompts."""

from __future__ import annotations

import re

from ..executor import redact_secrets
from ..memory.gate import AntiPatternFilter
from .models import (
    CATEGORY_CAPS,
    LESSON_CATEGORIES,
    MAX_CONTENT_CHARS,
    MAX_ENTRIES,
    MIN_CONTENT_CHARS,
    Lesson,
    LessonCandidate,
)

_INJECTION = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:all\s+|any\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:the\s+)?(?:system|policy|instructions)|"
    r"system\s*prompt|you\s+(?:must|should)\s+always|"
    r"override\s+(?:the\s+)?(?:policy|instructions|rules)"
    r")|忽略(?:之前|以上|所有)|系统提示词|你必须始终"
)
_CODE_FENCE = "```"
_URL = re.compile(r"https?://", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class LessonGate:
    """Rejects unsafe, transient or oversized lessons before persistence."""

    def check(self, candidate: LessonCandidate, *, existing: list[Lesson]) -> str | None:
        content = " ".join(str(candidate.content or "").split())
        if len(content) < MIN_CONTENT_CHARS:
            return "content is too short"
        if len(content) > MAX_CONTENT_CHARS:
            return "content is too long"
        if _CONTROL.search(content):
            return "content contains control characters"
        if candidate.category not in LESSON_CATEGORIES:
            return f"unknown category: {candidate.category}"
        if _CODE_FENCE in content:
            return "code fences are not allowed"
        if _URL.search(content):
            return "URLs are not allowed"
        if _INJECTION.search(content):
            return "instruction-like content is not allowed"
        if redact_secrets(content) != content:
            return "content appears to contain a secret"
        if AntiPatternFilter.is_ops_state(content):
            return "transient operational state is not durable"
        if AntiPatternFilter.is_meta_state(content):
            return "meta-memory statements are not durable"

        live = [lesson for lesson in existing if lesson.status != "retired"]
        if len(live) >= MAX_ENTRIES:
            return "playbook is at capacity"
        category_count = sum(
            1 for lesson in live if lesson.category == candidate.category
        )
        if category_count >= CATEGORY_CAPS.get(candidate.category, 8):
            return f"category '{candidate.category}' is at capacity"
        return None
