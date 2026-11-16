"""Work-item vocabulary and stage derivation.

A work item's stage is never stored: it is derived from the latest report and
any pending attention request, following the table in the dsh-superagent
execution document.  This keeps the persisted record append-only and avoids a
stale status that disagrees with the evidence.
"""

from __future__ import annotations

from typing import Any

REPORT_KINDS = (
    "progress",
    "waiting",
    "ready",
    "blocked",
    "failed",
    "dropped",
    "completed",
)

# Stages that cannot continue without a person.
PERSON_STAGES = frozenset(
    {"awaiting_answer", "awaiting_review", "blocked", "failed"}
)

STAGE_LABELS = {
    "observed": "observed (would accept)",
    "queued": "queued",
    "working": "working",
    "idle": "waiting for input",
    "interrupted": "interrupted by restart",
    "awaiting_answer": "awaiting answer",
    "awaiting_review": "awaiting review",
    "blocked": "blocked",
    "failed": "failed",
    "done": "done",
    "stopped": "stopped",
}

STAGE_ORDER = {
    "awaiting_answer": 0,
    "awaiting_review": 1,
    "blocked": 2,
    "failed": 3,
    "interrupted": 4,
    "working": 5,
    "queued": 6,
    "idle": 7,
    "observed": 8,
    "done": 9,
    "stopped": 10,
}


def item_stage(item: dict[str, Any]) -> str:
    """Derive the stage exactly as the execution table prescribes.

    Person-facing stages win over work stages; a report that asks for nothing
    is idle; an unfinished item without reports is queued.
    """

    status = str(item.get("status") or "open")
    if status == "stopped":
        return "stopped"
    if status == "done":
        return "done"
    if status == "proposed":
        return "observed"
    attention = item.get("attention")
    if isinstance(attention, dict) and attention.get("status") == "pending":
        return "awaiting_answer"
    reports = item.get("reports") or []
    latest = reports[-1] if reports else None
    if isinstance(latest, dict):
        kind = str(latest.get("kind") or "progress")
        if kind == "ready":
            return "awaiting_review"
        if kind in {"blocked", "failed"}:
            return kind
        if kind == "waiting":
            return "idle"
    assignments = item.get("assignments") or []
    if assignments and assignments[-1].get("status") == "running":
        return "working"
    if item.get("interrupted"):
        return "interrupted"
    if not reports:
        return "queued"
    return "working"


def needs_person(item: dict[str, Any]) -> bool:
    return item_stage(item) in PERSON_STAGES


def latest_report(item: dict[str, Any]) -> dict[str, Any] | None:
    reports = item.get("reports") or []
    latest = reports[-1] if reports else None
    return latest if isinstance(latest, dict) else None


def item_summary(item: dict[str, Any]) -> str:
    """One compact line suitable for prompts, tables and notifications."""

    stage = item_stage(item)
    label = STAGE_LABELS.get(stage, stage)
    line = f"W{item.get('id')} [{label}] {item.get('title', '').strip()}"
    report = latest_report(item)
    if report:
        summary = str(report.get("summary") or "").strip()
        if summary:
            line += f" - {summary}"
    attention = item.get("attention")
    if isinstance(attention, dict) and attention.get("status") == "pending":
        line += f" | question: {attention.get('question', '')}"
    return line


def sort_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda item: (
            STAGE_ORDER.get(item_stage(item), 99),
            int(item.get("id") or 0),
        ),
    )


def attention_pending(item: dict[str, Any]) -> bool:
    attention = item.get("attention")
    return isinstance(attention, dict) and attention.get("status") == "pending"
