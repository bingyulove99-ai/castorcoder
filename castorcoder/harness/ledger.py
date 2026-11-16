"""Append-only audit ledger for triggers, decisions and mandate changes.

dsh-superagent keeps every Trigger disposition and Eval Decision.  CastorCoder
has no external Sources, but the same facts still matter: what started a turn,
why an inferred work item was accepted or ignored, which policy version was in
force, and when a mandate was revoked.

The ledger is intentionally a plain JSONL file.  It is cheap to append, easy to
inspect, and never rewrites history.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from .store import append_jsonl, now, read_jsonl


def _compact(value: Any, limit: int = 800) -> Any:
    if isinstance(value, str):
        text = " ".join(value.split())
        return text if len(text) <= limit else text[: limit - 3] + "..."
    if isinstance(value, dict):
        return {str(key): _compact(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compact(item, limit) for item in value[:20]]
    return value


class HarnessLedger:
    """One JSONL audit stream per workspace."""

    def __init__(self, workspace_root: str | Path) -> None:
        root = Path(workspace_root).expanduser().resolve()
        self.path = root / ".castorcoder" / "superagent" / "ledger.jsonl"

    def record(self, kind: str, **fields: Any) -> dict[str, Any]:
        row = {
            "id": f"{kind}-{uuid.uuid4().hex[:10]}",
            "kind": kind,
            "at": now(),
            **_compact(fields),
        }
        append_jsonl(self.path, row)
        return row

    def recent(self, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return read_jsonl(self.path, kind=kind, limit=max(1, int(limit)))

    def decisions(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.recent("decision", limit=limit)

    def summary(self) -> dict[str, Any]:
        rows = read_jsonl(self.path)
        counts: dict[str, int] = {}
        for row in rows:
            key = str(row.get("kind") or "unknown")
            counts[key] = counts.get(key, 0) + 1
        return {
            "total": len(rows),
            "counts": counts,
            "last_at": rows[-1].get("at", "") if rows else "",
            "path": str(self.path),
        }

    def render(self, kind: str | None = None, limit: int = 12) -> str:
        rows = self.recent(kind, limit=limit)
        if not rows:
            return "Ledger is empty."
        lines = []
        for row in rows:
            label = str(row.get("kind") or "")
            at = str(row.get("at") or "")
            detail = str(
                row.get("reason")
                or row.get("summary")
                or row.get("source")
                or row.get("action")
                or ""
            )
            lines.append(f"{at} [{label}] {detail}".strip())
        return "\n".join(lines)
