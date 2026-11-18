"""Deterministic reflection: turn run signals into candidate lessons.

This is the offline counterpart of ACE's Reflector.  It is deliberately
heuristic: every lesson follows from evidence that already exists in the run
(loop guards, tool errors, verification results, user corrections), so the
baseline is cheap and testable without network access.
"""

from __future__ import annotations

import re

from .models import MAX_NEW_PER_CYCLE, LessonCandidate
from .signals import RunSignals


class Reflector:
    def reflect(
        self,
        signals: RunSignals,
        *,
        limit: int = MAX_NEW_PER_CYCLE,
    ) -> list[LessonCandidate]:
        candidates: list[LessonCandidate] = []
        triggers = _triggers(signals.task_keywords)

        if signals.loop_guard:
            candidates.append(
                LessonCandidate(
                    content=(
                        "When the same tool call fails twice with identical "
                        "arguments, stop repeating it: read the error, change one "
                        "input at a time, and retry deliberately."
                    ),
                    category="recovery",
                    triggers=triggers,
                    confidence=0.7,
                )
            )

        if signals.tool_errors and signals.error_snippets:
            snippet = _clip(signals.error_snippets[0], 140)
            candidates.append(
                LessonCandidate(
                    content=(
                        "Before retrying a failing tool, read its error instead of "
                        f"repeating the call: {snippet}"
                    ),
                    category="pitfall",
                    triggers=_triggers(signals.task_keywords, signals.tool_sequence),
                    confidence=0.6,
                )
            )

        if signals.max_rounds:
            candidates.append(
                LessonCandidate(
                    content=(
                        "Scope large tasks into checkpoints: make one focused edit, "
                        "run the relevant verification, then continue instead of "
                        "exploring until the round limit."
                    ),
                    category="strategy",
                    triggers=triggers,
                    confidence=0.6,
                )
            )

        if signals.empty_response:
            candidates.append(
                LessonCandidate(
                    content=(
                        "When a reasoning model returns an empty or truncated reply, "
                        "keep the visible answer short, lower effort, or raise "
                        "max_tokens before retrying."
                    ),
                    category="tool_usage",
                    triggers=triggers,
                    confidence=0.55,
                )
            )

        if signals.user_correction:
            candidates.append(
                LessonCandidate(
                    content=(
                        "When the user rejects an approach, confirm the intended "
                        "behavior and the smallest acceptable change before making "
                        "broad edits."
                    ),
                    category="preference",
                    triggers=triggers,
                    confidence=0.75,
                )
            )

        if signals.clean_success and signals.verification_ran and signals.tool_sequence:
            sequence = " -> ".join(signals.tool_sequence)
            focus = ", ".join(signals.task_keywords[:4]) or "similar coding tasks"
            candidates.append(
                LessonCandidate(
                    content=(
                        f"For {focus}, the verified workflow was: {sequence}; "
                        "repeat the order and run the same focused verification."
                    ),
                    category="strategy",
                    triggers=triggers,
                    confidence=0.65,
                )
            )

        deduped: list[LessonCandidate] = []
        seen: set[str] = set()
        for candidate in candidates:
            key = _normalize(candidate.content).lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(candidate)
            if len(deduped) >= limit:
                break
        return deduped


def _triggers(keywords: tuple[str, ...], extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    found: list[str] = []
    for token in (*keywords, *extra):
        clean = re.sub(r"[^A-Za-z0-9_一-鿿-]+", "", str(token)).lower()
        if len(clean) < 2 or clean in found:
            continue
        found.append(clean)
        if len(found) >= 6:
            break
    return tuple(found)


def _normalize(text: str) -> str:
    return " ".join(str(text or "").split())


def _clip(text: str, limit: int) -> str:
    clean = _normalize(text)
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."
