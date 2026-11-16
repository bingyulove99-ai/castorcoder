"""Persistent work-item board for the super-agent harness.

The board is workspace-scoped and stored next to the code index and memory
stores (``.castorcoder/superagent/work.json``).  Every mutation runs under an
advisory file lock, reloads the current file, and replaces the target
atomically.  A second CastorCoder process therefore cannot silently overwrite a
newer report, and a crash cannot leave a half-written board behind.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .models import (
    REPORT_KINDS,
    STAGE_LABELS,
    item_stage,
    item_summary,
    needs_person,
    sort_items,
)
from .store import FileLock, atomic_write_json, now, read_json


def board_path(workspace_root: str | Path) -> Path:
    root = Path(workspace_root).expanduser().resolve()
    return root / ".castorcoder" / "superagent" / "work.json"


class WorkBoard:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_open: int = 8,
        ledger=None,
    ) -> None:
        self.path = board_path(workspace_root)
        self.lock_path = self.path.with_suffix(".lock")
        self.max_open = max(1, int(max_open))
        self.ledger = ledger
        self._file_lock = FileLock(self.lock_path)
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._next_id = 1
        self._revision = 0
        self._last_changed: int | None = None
        with self._file_lock:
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
        items = data.get("items")
        if not isinstance(items, list):
            return
        for raw in items:
            if not isinstance(raw, dict):
                continue
            try:
                item_id = int(raw.get("id") or 0)
            except (TypeError, ValueError):
                continue
            if item_id <= 0 or not str(raw.get("title") or "").strip():
                continue
            item = {
                "id": item_id,
                "title": str(raw.get("title")).strip(),
                "objective": str(raw.get("objective") or ""),
                "status": str(raw.get("status") or "open"),
                "scope": str(raw.get("scope") or "edit"),
                "strength": str(raw.get("strength") or "explicit"),
                "policy_version": str(raw.get("policy_version") or ""),
                "rules": list(raw.get("rules") or []),
                "reports": [
                    report for report in raw.get("reports") or [] if isinstance(report, dict)
                ],
                "attention": raw.get("attention") if isinstance(raw.get("attention"), dict) else None,
                "interrupted": bool(raw.get("interrupted")),
                "outcome": str(raw.get("outcome") or ""),
                "stop_reason": str(raw.get("stop_reason") or ""),
                "mandate_status": str(raw.get("mandate_status") or "valid"),
                "revoked_reason": str(raw.get("revoked_reason") or ""),
                "workspace": str(raw.get("workspace") or ""),
                "branch": str(raw.get("branch") or ""),
                "prepare_error": str(raw.get("prepare_error") or ""),
                "assignments": [
                    entry
                    for entry in raw.get("assignments") or []
                    if isinstance(entry, dict)
                ],
                "created_at": str(raw.get("created_at") or ""),
                "updated_at": str(raw.get("updated_at") or ""),
            }
            self._items.append(item)
            self._next_id = max(self._next_id, item_id + 1)

    def _save(self) -> None:
        payload = {
            "version": 2,
            "next_id": self._next_id,
            "updated_at": now(),
            "items": self._items,
        }
        atomic_write_json(self.path, payload)

    def _reload_locked(self) -> None:
        self._items = []
        self._next_id = 1
        self._load()

    def _log(self, action: str, item: dict[str, Any], **fields: Any) -> None:
        if self.ledger is None:
            return
        self.ledger.record(
            "work",
            action=action,
            work_id=item.get("id"),
            title=item.get("title", ""),
            stage=item_stage(item),
            **fields,
        )

    # ---- reads -------------------------------------------------------
    @property
    def revision(self) -> int:
        return self._revision

    def last_changed(self) -> dict[str, Any] | None:
        with self._lock:
            if self._last_changed is None:
                return None
            item = self.get(self._last_changed)
            return dict(item) if item else None

    def get(self, item_id: int) -> dict[str, Any] | None:
        with self._lock, self._file_lock:
            self._reload_locked()
            return next(
                (dict(item) for item in self._items if int(item["id"]) == int(item_id)),
                None,
            )

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock, self._file_lock:
            self._reload_locked()
            return [
                {**dict(item), "stage": item_stage(item)}
                for item in sort_items(list(self._items))
            ]

    def open_items(self) -> list[dict[str, Any]]:
        return [
            item
            for item in self.snapshot()
            if item.get("status") == "open"
        ]

    def needs_person(self) -> list[dict[str, Any]]:
        return [item for item in self.snapshot() if needs_person(item)]

    def summary(self) -> dict[str, Any]:
        items = self.snapshot()
        counts: dict[str, int] = {}
        for item in items:
            stage = str(item.get("stage") or "queued")
            counts[stage] = counts.get(stage, 0) + 1
        return {
            "total": len(items),
            "open": sum(1 for item in items if item.get("status") == "open"),
            "needs_person": sum(1 for item in items if needs_person(item)),
            "assignments_running": sum(
                1
                for item in items
                if (item.get("assignments") or [])
                and (item.get("assignments") or [{}])[-1].get("status") == "running"
            ),
            "stages": counts,
        }

    # ---- writes ------------------------------------------------------
    def create(
        self,
        title: str,
        objective: str = "",
        *,
        scope: str = "edit",
        strength: str = "explicit",
        policy_version: str = "",
        rules: list[str] | None = None,
        proposed: bool = False,
    ) -> dict[str, Any]:
        title = str(title or "").strip()
        if not title:
            raise ValueError("Work item title cannot be empty")
        with self._lock, self._file_lock:
            self._reload_locked()
            open_count = sum(
                1 for item in self._items if item.get("status") in {"open", "proposed"}
            )
            if open_count >= self.max_open:
                raise ValueError(
                    f"Too many open work items ({open_count}); finish or stop one first"
                )
            item = {
                "id": self._next_id,
                "title": title,
                "objective": str(objective or "").strip(),
                "status": "proposed" if proposed else "open",
                "scope": scope if scope in {"read", "edit", "execute", "full"} else "edit",
                "strength": strength,
                "policy_version": policy_version,
                "rules": list(rules or []),
                "reports": [],
                "attention": None,
                "interrupted": False,
                "outcome": "",
                "stop_reason": "",
                "mandate_status": "valid",
                "revoked_reason": "",
                "workspace": "",
                "branch": "",
                "prepare_error": "",
                "assignments": [],
                "created_at": now(),
                "updated_at": now(),
            }
            self._next_id += 1
            self._items.append(item)
            self._touch(item["id"])
            self._save()
            self._log("created", item, strength=strength, rules=item["rules"])
            return dict(item)

    def report(
        self,
        item_id: int,
        kind: str,
        summary: str,
        *,
        details: str = "",
        tests: str = "",
        risks: str = "",
    ) -> dict[str, Any]:
        if kind not in REPORT_KINDS:
            raise ValueError(
                f"Invalid report kind '{kind}'; use {', '.join(REPORT_KINDS)}"
            )
        summary = str(summary or "").strip()
        if not summary:
            raise ValueError("Report summary cannot be empty")
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            if item.get("status") == "proposed":
                raise ValueError(
                    f"Work item W{item_id} is only observed; a person must accept it first"
                )
            if item.get("status") == "stopped":
                raise ValueError(f"Work item W{item_id} is stopped")
            item.setdefault("reports", []).append({
                "kind": kind,
                "summary": summary,
                "details": str(details or "").strip(),
                "tests": str(tests or "").strip(),
                "risks": str(risks or "").strip(),
                "at": now(),
            })
            item["interrupted"] = False
            if kind in {"dropped", "completed"}:
                item["status"] = "done"
                item["outcome"] = kind
                item["attention"] = None
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("report", item, report_kind=kind, summary=summary)
            return dict(item)

    def ask(
        self,
        item_id: int,
        question: str,
        options: list[str] | None = None,
    ) -> dict[str, Any]:
        question = str(question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty")
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            if item.get("status") != "open":
                raise ValueError(f"Work item W{item_id} is not open")
            existing = item.get("attention")
            if isinstance(existing, dict) and existing.get("status") == "pending":
                raise ValueError(
                    f"W{item_id} already has a pending question; answer it before asking another"
                )
            item["attention"] = {
                "question": question,
                "options": [str(option) for option in options or []],
                "answer": "",
                "status": "pending",
                "at": now(),
            }
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("asked", item, question=question)
            return dict(item)

    def answer(self, item_id: int, answer: str) -> dict[str, Any]:
        answer = str(answer or "").strip()
        if not answer:
            raise ValueError("Answer cannot be empty")
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            attention = item.get("attention")
            if not isinstance(attention, dict) or attention.get("status") != "pending":
                raise ValueError(f"Work item W{item_id} has no pending question")
            attention["answer"] = answer
            attention["status"] = "answered"
            attention["answered_at"] = now()
            item.setdefault("reports", []).append({
                "kind": "progress",
                "summary": f"Attention answered: {answer}",
                "details": "",
                "tests": "",
                "risks": "",
                "at": now(),
            })
            item["interrupted"] = False
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("answered", item, answer=answer)
            return dict(item)

    def accept(self, item_id: int, policy=None) -> dict[str, Any]:
        """Turn an observed proposal into open work (a person's decision)."""

        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            if item.get("status") != "proposed":
                raise ValueError(f"Work item W{item_id} is not awaiting acceptance")
            if policy is not None:
                ok, reason = policy.rule_basis_holds(item)
                if not ok:
                    raise ValueError(
                        f"W{item_id}'s mandate no longer holds: {reason}"
                    )
            item["status"] = "open"
            item["accepted_at"] = now()
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("accepted", item)
            return dict(item)

    def complete(self, item_id: int, outcome: str = "completed") -> dict[str, Any]:
        return self.report(item_id, "completed", outcome or "completed")

    def stop(self, item_id: int, reason: str = "") -> dict[str, Any]:
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            item["status"] = "stopped"
            item["outcome"] = "stopped"
            item["stop_reason"] = str(reason or "").strip()
            item["attention"] = None
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("stopped", item, reason=reason)
            return dict(item)

    def mark_interrupted(self) -> int:
        """Mark open working items as interrupted after a host restart."""

        changed = 0
        with self._lock, self._file_lock:
            self._reload_locked()
            for item in self._items:
                if item.get("status") != "open":
                    continue
                if item_stage(item) == "working":
                    item["interrupted"] = True
                    item["updated_at"] = now()
                    changed += 1
            if changed:
                self._revision += 1
                self._save()
        return changed

    def revalidate(self, policy) -> list[dict[str, Any]]:
        """Revoke inferred mandates that no longer hold under the policy."""

        revoked: list[dict[str, Any]] = []
        with self._lock, self._file_lock:
            self._reload_locked()
            for item in self._items:
                if item.get("status") != "open":
                    continue
                ok, reason = policy.revalidate(item)
                if ok:
                    continue
                item["status"] = "stopped"
                item["outcome"] = "mandate_revoked"
                item["mandate_status"] = "revoked"
                item["revoked_reason"] = str(reason)
                item["stop_reason"] = f"mandate revoked: {reason}"
                item["attention"] = None
                item["updated_at"] = now()
                revoked.append(dict(item))
            if revoked:
                self._revision += 1
                self._save()
                for item in revoked:
                    self._log("mandate_revoked", item, reason=item["revoked_reason"])
        return revoked

    # ---- assignments -------------------------------------------------
    def start_assignment(
        self,
        item_id: int,
        *,
        executor: str,
        workspace: str = "",
        branch: str = "",
    ) -> dict[str, Any]:
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            if item.get("status") != "open":
                raise ValueError(f"Work item W{item_id} is not open")
            assignments = item.setdefault("assignments", [])
            assignment = {
                "id": f"A{len(assignments) + 1}",
                "executor": str(executor or "worker"),
                "status": "running",
                "started_at": now(),
                "ended_at": "",
                "workspace": str(workspace or ""),
                "branch": str(branch or ""),
                "result": "",
            }
            assignments.append(assignment)
            item["workspace"] = assignment["workspace"]
            item["branch"] = assignment["branch"]
            item["interrupted"] = False
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("assignment_started", item, assignment=assignment["id"])
            return dict(assignment)

    def end_assignment(
        self,
        item_id: int,
        assignment_id: str,
        *,
        status: str = "ended",
        result: str = "",
    ) -> dict[str, Any]:
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            assignment = next(
                (
                    entry
                    for entry in item.get("assignments") or []
                    if str(entry.get("id")) == str(assignment_id)
                ),
                None,
            )
            if assignment is None:
                raise ValueError(f"Unknown assignment {assignment_id} on W{item_id}")
            assignment["status"] = str(status or "ended")
            assignment["ended_at"] = now()
            assignment["result"] = str(result or "")[:4000]
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("assignment_ended", item, assignment=assignment_id)
            return dict(assignment)

    def set_workspace(
        self, item_id: int, workspace: str, *, branch: str = "", error: str = ""
    ) -> dict[str, Any]:
        with self._lock, self._file_lock:
            self._reload_locked()
            item = self._require(item_id)
            item["workspace"] = str(workspace or "")
            item["branch"] = str(branch or "")
            item["prepare_error"] = str(error or "")
            item["updated_at"] = now()
            self._touch(item_id)
            self._save()
            self._log("workspace", item, workspace=workspace, error=error)
            return dict(item)

    # ---- rendering ---------------------------------------------------
    def render(self) -> str:
        items = self.snapshot()
        if not items:
            return "Work board is empty."
        lines = []
        for item in items:
            stage = str(item.get("stage") or "queued")
            lines.append(
                f"W{item['id']} [{STAGE_LABELS.get(stage, stage)}] {item['title']}"
            )
            report = (item.get("reports") or [])
            if report:
                latest = report[-1]
                line = f"    {latest.get('kind')}: {latest.get('summary')}"
                if latest.get("tests"):
                    line += f" | tests: {latest['tests']}"
                lines.append(line)
            attention = item.get("attention")
            if isinstance(attention, dict) and attention.get("status") == "pending":
                lines.append(f"    question: {attention.get('question')}")
            if item.get("rules"):
                lines.append(f"    rules: {', '.join(item['rules'])}")
            if item.get("workspace"):
                lines.append(f"    workspace: {item['workspace']}")
            if item.get("interrupted"):
                lines.append("    state: interrupted by a restart; verify before repeating work")
            if item.get("mandate_status") == "revoked":
                lines.append(f"    mandate revoked: {item.get('revoked_reason', '')}")
        return "\n".join(lines)

    def context_lines(self, limit: int = 8) -> list[str]:
        """Compact lines for the generated harness prompt section."""

        items = sort_items(
            [item for item in self.snapshot() if item.get("status") == "open"]
        )[:limit]
        return [item_summary(item) for item in items]

    # ---- internals ---------------------------------------------------
    def _require(self, item_id: int) -> dict[str, Any]:
        item = next(
            (item for item in self._items if int(item["id"]) == int(item_id)),
            None,
        )
        if item is None:
            raise ValueError(f"Unknown work item: W{item_id}")
        return item

    def _touch(self, item_id: int) -> None:
        self._revision += 1
        self._last_changed = int(item_id)


def load_work_snapshot(workspace_root: str | Path) -> dict[str, Any]:
    """Read-only snapshot for the dashboard and diagnostics."""

    board = WorkBoard(workspace_root)
    return {"items": board.snapshot(), "summary": board.summary()}
