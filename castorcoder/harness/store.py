"""Durable, cross-process primitives shared by the harness stores.

The harness keeps several small JSON/JSONL files under
``.castorcoder/superagent``.  They are deliberately simple enough to inspect
with an editor, but a long-running agent may be resumed by a second process and
the dashboard reads the same files.  This module supplies the two pieces that
make that safe on Windows and POSIX:

* an advisory file lock, re-entrant per thread;
* atomic JSON replacement and locked JSONL appends.

The lock is advisory: every harness writer must use it.  It is not a security
boundary and does not protect files the rest of CastorCoder writes.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _lock_for(path: Path) -> threading.RLock:
    key = str(path.expanduser().resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[key] = lock
        return lock


class FileLock:
    """Advisory inter-process lock with in-process thread re-entrancy."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._thread_lock = _lock_for(self.path)
        self._depth = 0
        self._handle = None

    def __enter__(self) -> FileLock:
        self._thread_lock.acquire()
        try:
            if self._depth == 0:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                handle = open(self.path, "a+b")
                self._handle = handle
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0, os.SEEK_END)
                    if handle.tell() == 0:
                        handle.write(b"\0")
                        handle.flush()
                    handle.seek(0)
                    deadline = time.monotonic() + 30.0
                    while True:
                        try:
                            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            if time.monotonic() >= deadline:
                                raise
                            time.sleep(0.05)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            self._depth += 1
            return self
        except Exception:
            self._close_handle()
            self._thread_lock.release()
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        self._depth = max(0, self._depth - 1)
        if self._depth == 0:
            self._close_handle()
        self._thread_lock.release()

    def _close_handle(self) -> None:
        handle = self._handle
        self._handle = None
        if handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                handle.close()


def read_json(path: str | Path, default: Any = None) -> Any:
    try:
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return default
    return data


def atomic_write_json(path: str | Path, payload: Any) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(target)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with (
        FileLock(target.with_suffix(target.suffix + ".lock")),
        target.open("a", encoding="utf-8") as handle,
    ):
        handle.write(line)


def read_jsonl(
    path: str | Path,
    *,
    limit: int | None = None,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    target = Path(path).expanduser().resolve()
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(row, dict):
            continue
        if kind is not None and str(row.get("kind") or "") != kind:
            continue
        rows.append(row)
    if limit is not None:
        rows = rows[-max(0, int(limit)) :]
    return rows
