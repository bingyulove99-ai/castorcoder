"""Small, actionable health snapshot for the harness stores.

The dashboard already shows tickets and jobs.  This module answers the second
panel question from dsh-superagent: *is the system healthy and doing the right
things?*  It only reports facts a person can act on; a healthy harness stays
quiet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .board import load_work_snapshot
from .jobs import load_job_snapshot
from .ledger import HarnessLedger
from .outbox import load_outbox_snapshot
from .worktree import WorktreeManager


def load_health_snapshot(
    workspace_root: str | Path,
    *,
    autonomy_mode: str = "",
    enabled_rules: int | None = None,
) -> dict[str, Any]:
    root = Path(workspace_root).expanduser().resolve()
    checks: list[dict[str, Any]] = []

    try:
        work = load_work_snapshot(root)
        summary = work.get("summary") or {}
        checks.append({
            "name": "work-board",
            "status": "attention" if summary.get("needs_person") else "ok",
            "detail": (
                f"{summary.get('open', 0)} open, "
                f"{summary.get('needs_person', 0)} need a person"
            ),
        })
    except Exception as exc:
        checks.append({"name": "work-board", "status": "error", "detail": str(exc)})
        summary = {}

    try:
        jobs = load_job_snapshot(root)
        bad = int(jobs.get("failed", 0)) + int(jobs.get("interrupted", 0))
        checks.append({
            "name": "background-jobs",
            "status": "attention" if bad else "ok",
            "detail": (
                f"{jobs.get('running', 0)} running, "
                f"{jobs.get('completed', 0)} done, {bad} failed/interrupted"
            ),
        })
    except Exception as exc:
        checks.append({"name": "background-jobs", "status": "error", "detail": str(exc)})
        jobs = {}

    try:
        outbox = load_outbox_snapshot(root)
        checks.append({
            "name": "outbox",
            "status": "attention" if outbox.get("failed") else "ok",
            "detail": (
                f"{outbox.get('pending', 0)} pending, "
                f"{outbox.get('inflight', 0)} in flight, "
                f"{outbox.get('failed', 0)} failed"
            ),
        })
    except Exception as exc:
        checks.append({"name": "outbox", "status": "error", "detail": str(exc)})
        outbox = {}

    try:
        ledger = HarnessLedger(root).summary()
        checks.append({
            "name": "ledger",
            "status": "ok",
            "detail": f"{ledger.get('total', 0)} records",
        })
    except Exception as exc:
        checks.append({"name": "ledger", "status": "error", "detail": str(exc)})
        ledger = {}

    try:
        worktrees = WorktreeManager(root).list()
        checks.append({
            "name": "worktrees",
            "status": "ok",
            "detail": f"{len(worktrees)} worktree(s)",
        })
    except Exception as exc:
        checks.append({"name": "worktrees", "status": "error", "detail": str(exc)})
        worktrees = []

    if autonomy_mode:
        rules = int(enabled_rules or 0)
        if autonomy_mode == "auto" and rules == 0:
            status = "attention"
            detail = "auto mode has no enabled rule; inferred work will be refused"
        else:
            status = "ok"
            detail = f"mode={autonomy_mode}, {rules} enabled rule(s)"
        checks.append({"name": "autonomy", "status": status, "detail": detail})

    worst = "ok"
    for check in checks:
        if check["status"] == "error":
            worst = "error"
            break
        if check["status"] == "attention":
            worst = "attention"
    return {
        "status": worst,
        "checks": checks,
        "work": summary,
        "jobs": jobs,
        "outbox": outbox,
        "ledger": ledger,
        "worktrees": worktrees,
    }
