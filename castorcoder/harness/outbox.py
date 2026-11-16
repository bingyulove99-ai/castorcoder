"""Durable notification outbox with explicit delivery acknowledgement.

The first harness version marked a background job as notified as soon as a turn
started.  If the process died before the model saw the injected note, the result
was lost.  This outbox makes delivery a small transaction:

* a notification is enqueued once, keyed by its source event;
* a turn *claims* pending items and receives them in its system context;
* only a successful model response acknowledges the claim;
* a failed or cancelled turn releases the claim, so the next turn sees it again.

Items survive a restart.  Claims older than five minutes are reclaimed, which
covers a process that died between claiming and acknowledging.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from .store import FileLock, atomic_write_json, now, read_json

_CLAIM_TTL_S = 300


class NotificationOutbox:
    def __init__(self, workspace_root: str | Path, *, max_items: int = 500) -> None:
        root = Path(workspace_root).expanduser().resolve()
        self.path = root / ".castorcoder" / "superagent" / "outbox.json"
        self.lock_path = self.path.with_suffix(".lock")
        self.max_items = max(20, int(max_items))
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._next_id = 1
        with self._lock, FileLock(self.lock_path):
            self._load()

    # ---- persistence ------------------------------------------------
    def _load(self) -> None:
        data = read_json(self.path, {})
        if not isinstance(data, dict):
            return
        try:
            self._next_id = max(1, int(data.get("next_id") or 1))
        except (TypeError, ValueError):
            self._next_id = 1
        raw_items = data.get("items")
        if not isinstance(raw_items, list):
            return
        reclaimed = False
        for raw in raw_items:
            if not isinstance(raw, dict) or not raw.get("id") or not raw.get("kind"):
                continue
            item = {
                "id": str(raw["id"]),
                "key": str(raw.get("key") or ""),
                "kind": str(raw["kind"]),
                "payload": raw.get("payload") if isinstance(raw.get("payload"), dict) else {},
                "status": str(raw.get("status") or "pending"),
                "attempts": int(raw.get("attempts") or 0),
                "created_at": str(raw.get("created_at") or ""),
                "updated_at": str(raw.get("updated_at") or ""),
                "leased_at": str(raw.get("leased_at") or ""),
                "last_error": str(raw.get("last_error") or ""),
            }
            if item["status"] == "inflight" and self._expired(item):
                item["status"] = "pending"
                item["leased_at"] = ""
                reclaimed = True
            if item["status"] not in {"pending", "inflight", "delivered", "failed"}:
                item["status"] = "pending"
            self._items.append(item)
            suffix = item["id"].rsplit("-", 1)[-1]
            if suffix.isdigit():
                self._next_id = max(self._next_id, int(suffix) + 1)
        if reclaimed:
            self._save()

    def _save(self) -> None:
        delivered = [item for item in self._items if item["status"] == "delivered"]
        if len(delivered) > self.max_items // 2:
            keep = {item["id"] for item in delivered[-(self.max_items // 2) :]}
            self._items = [
                item
                for item in self._items
                if item["status"] != "delivered" or item["id"] in keep
            ]
        payload = {
            "version": 1,
            "next_id": self._next_id,
            "updated_at": now(),
            "items": self._items,
        }
        atomic_write_json(self.path, payload)

    @staticmethod
    def _expired(item: dict[str, Any]) -> bool:
        if not item.get("leased_at"):
            return True
        try:
            leased = time.mktime(
                time.strptime(str(item["leased_at"]), "%Y-%m-%dT%H:%M:%S")
            )
        except (ValueError, OverflowError):
            return True
        return time.time() - leased > _CLAIM_TTL_S

    def _find(self, notification_id: str) -> dict[str, Any] | None:
        return next(
            (item for item in self._items if item["id"] == notification_id),
            None,
        )

    # ---- public API --------------------------------------------------
    def enqueue(
        self,
        kind: str,
        payload: dict[str, Any],
        *,
        key: str = "",
    ) -> dict[str, Any]:
        """Queue one notification, de-duplicating by ``key`` while it is live."""

        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            if key:
                existing = next(
                    (
                        item
                        for item in self._items
                        if item.get("key") == key
                        and item.get("status") in {"pending", "inflight"}
                    ),
                    None,
                )
                if existing is not None:
                    return dict(existing)
            item = {
                "id": f"n-{self._next_id}",
                "key": str(key or ""),
                "kind": str(kind),
                "payload": dict(payload or {}),
                "status": "pending",
                "attempts": 0,
                "created_at": now(),
                "updated_at": now(),
                "leased_at": "",
                "last_error": "",
            }
            self._next_id += 1
            self._items.append(item)
            self._save()
            return dict(item)

    def claim(self, limit: int = 20, *, kinds: set[str] | None = None) -> list[dict[str, Any]]:
        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            claimed = []
            for item in self._items:
                if len(claimed) >= max(1, int(limit)):
                    break
                if item["status"] != "pending":
                    continue
                if kinds is not None and item["kind"] not in kinds:
                    continue
                item["status"] = "inflight"
                item["leased_at"] = now()
                item["updated_at"] = now()
                claimed.append(dict(item))
            if claimed:
                self._save()
            return claimed

    def ack(self, notification_ids: list[str]) -> int:
        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            changed = 0
            wanted = set(notification_ids)
            for item in self._items:
                if item["id"] in wanted and item["status"] == "inflight":
                    item["status"] = "delivered"
                    item["leased_at"] = ""
                    item["updated_at"] = now()
                    changed += 1
            if changed:
                self._save()
            return changed

    def release(self, notification_ids: list[str], *, error: str = "") -> int:
        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            changed = 0
            wanted = set(notification_ids)
            for item in self._items:
                if item["id"] not in wanted or item["status"] != "inflight":
                    continue
                item["attempts"] = int(item.get("attempts") or 0) + 1
                item["status"] = "failed" if item["attempts"] >= 5 else "pending"
                item["leased_at"] = ""
                item["last_error"] = str(error or "")[:300]
                item["updated_at"] = now()
                changed += 1
            if changed:
                self._save()
            return changed

    def pending(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            return [
                dict(item)
                for item in self._items
                if item["status"] == "pending"
            ][: max(1, int(limit))]

    def summary(self) -> dict[str, Any]:
        with self._lock, FileLock(self.lock_path):
            self._load_locked()
            counts: dict[str, int] = {}
            for item in self._items:
                counts[item["status"]] = counts.get(item["status"], 0) + 1
            pending = [item for item in self._items if item["status"] == "pending"]
            oldest = pending[0]["created_at"] if pending else ""
            return {
                "total": len(self._items),
                "pending": counts.get("pending", 0),
                "inflight": counts.get("inflight", 0),
                "delivered": counts.get("delivered", 0),
                "failed": counts.get("failed", 0),
                "oldest_pending_at": oldest,
            }

    def render(self, limit: int = 12) -> str:
        items = self.pending(limit=limit)
        if not items:
            return "No pending notifications."
        return "\n".join(
            f"{item['id']} [{item['kind']}] "
            f"{str(item['payload'].get('summary') or item['payload'].get('command') or '')[:120]}"
            for item in items
        )

    def _load_locked(self) -> None:
        self._items = []
        self._next_id = 1
        self._load()


def load_outbox_snapshot(workspace_root: str | Path) -> dict[str, Any]:
    return NotificationOutbox(workspace_root).summary()
