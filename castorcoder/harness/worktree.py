"""Per-work-item execution directories.

A dispatched worker should not edit the user's checkout while the parent turn
is still reading it.  When the workspace is a Git repository, this module
creates one ``git worktree`` and branch per work item, plus an optional prepare
command (for example ``uv sync`` or ``pnpm install``).  Non-Git workspaces fall
back to the shared root with an explicit warning rather than pretending a bare
directory is an isolated checkout.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any


def _slug(text: str, limit: int = 40) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(text or "")).strip("-").lower()
    return (value or "work")[:limit]


def _run(
    args: list[str],
    cwd: Path,
    *,
    timeout: float = 60.0,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class WorktreeManager:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        enabled: bool = True,
        prepare: str = "",
    ) -> None:
        self.root = Path(workspace_root).expanduser().resolve()
        self.base = self.root / ".castorcoder" / "superagent" / "worktrees"
        self.enabled = bool(enabled)
        self.prepare = str(prepare or "").strip()

    def is_git(self) -> bool:
        try:
            result = _run(
                ["git", "rev-parse", "--is-inside-work-tree"], self.root, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return result.returncode == 0 and result.stdout.strip().lower() == "true"

    def branch_name(self, item_id: int, title: str) -> str:
        return f"castorcoder/W{int(item_id)}-{_slug(title)}"

    def create(self, item_id: int, title: str) -> dict[str, Any]:
        if not self.enabled:
            return {
                "path": str(self.root),
                "branch": "",
                "kind": "shared",
                "error": "worktree isolation is disabled",
            }
        if not self.is_git():
            return {
                "path": str(self.root),
                "branch": "",
                "kind": "shared",
                "error": (
                    "workspace is not a Git repository; the dispatched worker "
                    "shares the main checkout"
                ),
            }
        path = self.base / f"W{int(item_id)}"
        branch = self.branch_name(item_id, title)
        if path.exists():
            return {
                "path": str(path),
                "branch": branch,
                "kind": "worktree",
                "error": "",
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        branch_exists = _run(
            ["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
            self.root,
            timeout=15,
        ).returncode == 0
        if branch_exists:
            args = ["git", "worktree", "add", str(path), branch]
        else:
            args = ["git", "worktree", "add", "-b", branch, str(path), "HEAD"]
        result = _run(args, self.root, timeout=120)
        if result.returncode != 0:
            return {
                "path": str(self.root),
                "branch": "",
                "kind": "shared",
                "error": (
                    "git worktree add failed: "
                    + (result.stderr or result.stdout or "unknown error").strip()[:500]
                ),
            }
        error = ""
        if self.prepare:
            try:
                prepared = subprocess.run(
                    self.prepare,
                    cwd=str(path),
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = f"prepare command failed: {type(exc).__name__}: {exc}"
            else:
                if prepared.returncode != 0:
                    error = (
                        "prepare command exited "
                        f"{prepared.returncode}: "
                        + (prepared.stderr or prepared.stdout or "").strip()[:500]
                    )
        return {
            "path": str(path),
            "branch": branch,
            "kind": "worktree",
            "error": error,
        }

    def remove(self, item_id: int) -> dict[str, Any]:
        path = self.base / f"W{int(item_id)}"
        if not path.exists():
            return {"path": str(path), "removed": False, "error": ""}
        if self.is_git():
            result = _run(
                ["git", "worktree", "remove", "--force", str(path)],
                self.root,
                timeout=60,
            )
            if result.returncode == 0:
                return {"path": str(path), "removed": True, "error": ""}
            return {
                "path": str(path),
                "removed": False,
                "error": (result.stderr or result.stdout or "").strip()[:500],
            }
        try:
            path.rmdir()
        except OSError as exc:
            return {"path": str(path), "removed": False, "error": str(exc)}
        return {"path": str(path), "removed": True, "error": ""}

    def list(self) -> list[dict[str, Any]]:
        if not self.base.is_dir():
            return []
        return [
            {"path": str(path), "name": path.name}
            for path in sorted(self.base.iterdir())
            if path.is_dir()
        ]
