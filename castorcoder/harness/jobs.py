"""Background shell jobs with durable status and wake-up results.

A coding agent often starts a test suite or a dev server that outlives a
single model round.  The dsh-superagent harness moves such commands to
background jobs, keeps the worker slot, and wakes the agent with the result
instead of polling.  This module provides the same pieces for CastorCoder:

* each job owns a log file under ``.castorcoder/superagent/jobs``;
* metadata is written atomically after every state change;
* a daemon monitor thread records completion without blocking the turn;
* ``drain_completed`` returns jobs the agent has not been told about yet, so a
  later turn can start with a compact result note.

Jobs are local processes, not a sandbox: commands still pass through the
normal workspace/permission policy before they reach this manager.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .store import FileLock, atomic_write_json

_JOB_ID_RE = re.compile(r"^job-\d+$")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _dir(workspace_root: str | Path) -> Path:
    root = Path(workspace_root).expanduser().resolve()
    return root / ".castorcoder" / "superagent" / "jobs"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(code)
                )
                return bool(ok) and code.value == 259  # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        os.kill(int(pid), 0)
        return True
    except (OSError, AttributeError, ValueError):
        return False


def _terminate_pid(pid: int | None) -> bool:
    """Terminate a process this manager did not start (dashboard/orphan)."""

    if not pid or pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x0001, False, int(pid))
            if not handle:
                return False
            try:
                return bool(ctypes.windll.kernel32.TerminateProcess(handle, 1))
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        import signal

        os.kill(int(pid), signal.SIGTERM)
        return True
    except (OSError, AttributeError, ValueError):
        return False


@dataclass
class Job:
    id: str
    command: str
    status: str = "running"
    pid: int | None = None
    name: str = ""
    started_at: str = ""
    ended_at: str = ""
    exit_code: int | None = None
    encoding: str = "utf-8"
    cwd: str = ""
    log_path: str = ""
    notified: bool = False
    note: str = ""

    @property
    def elapsed_s(self) -> float:
        try:
            started = time.mktime(time.strptime(self.started_at, "%Y-%m-%dT%H:%M:%S"))
        except (ValueError, OverflowError):
            return 0.0
        if self.ended_at:
            try:
                ended = time.mktime(time.strptime(self.ended_at, "%Y-%m-%dT%H:%M:%S"))
            except (ValueError, OverflowError):
                ended = time.time()
        else:
            ended = time.time()
        return max(0.0, ended - started)

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["elapsed_s"] = round(self.elapsed_s, 1)
        return data

    def copy(self) -> Job:
        return Job(**{name: getattr(self, name) for name in self.__dataclass_fields__})


class BackgroundJobManager:
    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_running: int = 4,
        cwd: str | Path | None = None,
    ) -> None:
        self.root = _dir(workspace_root)
        self.meta_path = self.root / "jobs.json"
        self.lock_path = self.meta_path.with_suffix(".lock")
        self.cwd = str(Path(cwd or workspace_root).expanduser().resolve())
        self.max_running = max(1, int(max_running))
        self._file_lock = FileLock(self.lock_path)
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._next_id = 1
        with self._file_lock:
            self._load()

    # ---- persistence ------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        try:
            self._next_id = max(1, int(data.get("next_id") or 1))
        except (TypeError, ValueError):
            self._next_id = 1
        raw_jobs = data.get("jobs")
        if not isinstance(raw_jobs, list):
            return
        changed = False
        for raw in raw_jobs:
            if not isinstance(raw, dict) or not _JOB_ID_RE.match(str(raw.get("id") or "")):
                continue
            command = str(raw.get("command") or "")
            if not command:
                continue
            job = Job(
                id=str(raw["id"]),
                command=command,
                status=str(raw.get("status") or "interrupted"),
                pid=raw.get("pid") if isinstance(raw.get("pid"), int) else None,
                name=str(raw.get("name") or ""),
                started_at=str(raw.get("started_at") or ""),
                ended_at=str(raw.get("ended_at") or ""),
                exit_code=raw.get("exit_code") if isinstance(raw.get("exit_code"), int) else None,
                encoding=str(raw.get("encoding") or "utf-8"),
                cwd=str(raw.get("cwd") or ""),
                log_path=str(raw.get("log_path") or ""),
                notified=bool(raw.get("notified")),
                note=str(raw.get("note") or ""),
            )
            if job.status == "running" and not _pid_alive(job.pid):
                job.status = "interrupted"
                job.ended_at = job.ended_at or _now()
                job.note = "process ended while the host was not attached"
                changed = True
            self._jobs[job.id] = job
            self._next_id = max(self._next_id, int(job.id.split("-")[-1]) + 1)
        if changed:
            self._save()

    def _save(self) -> None:
        payload = {
            "version": 1,
            "next_id": self._next_id,
            "updated_at": _now(),
            "jobs": [job.as_dict() for job in self._jobs.values()],
        }
        with contextlib.suppress(OSError):
            atomic_write_json(self.meta_path, payload)

    # ---- lifecycle ---------------------------------------------------
    def start(
        self,
        command: str,
        *,
        argv: list[str] | None = None,
        use_shell: bool = False,
        encoding: str | None = None,
        cwd: str | Path | None = None,
        name: str = "",
        env: dict[str, str] | None = None,
    ) -> Job:
        command = str(command or "").strip()
        if not command:
            raise ValueError("Command cannot be empty")
        with self._lock, self._file_lock:
            running = sum(1 for job in self._jobs.values() if job.status == "running")
            if running >= self.max_running:
                raise ValueError(
                    f"Background job limit reached ({self.max_running}); "
                    "wait for or kill a running job first"
                )
            job_id = f"job-{self._next_id}"
            self._next_id += 1
            self.root.mkdir(parents=True, exist_ok=True)
            log_path = self.root / f"{job_id}.log"
            job = Job(
                id=job_id,
                command=command,
                name=str(name or "").strip(),
                pid=None,
                encoding=encoding or "utf-8",
                cwd=str(cwd or self.cwd),
                log_path=str(log_path),
                started_at=_now(),
            )
            environment = dict(os.environ)
            if env:
                environment.update({str(key): str(value) for key, value in env.items()})
            if os.name == "nt":
                environment.setdefault("LANG", "C.UTF-8")
                environment.setdefault("LC_ALL", "C.UTF-8")
            try:
                with open(log_path, "wb") as handle:
                    proc = subprocess.Popen(
                        argv if argv is not None else command,
                        shell=use_shell,
                        cwd=job.cwd,
                        env=environment,
                        stdin=subprocess.DEVNULL,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                    )
            except OSError as exc:
                raise ValueError(f"Cannot create job log: {exc}") from exc
            job.pid = proc.pid
            self._jobs[job.id] = job
            self._procs[job.id] = proc
            self._save()
        monitor = threading.Thread(
            target=self._monitor,
            args=(job_id, proc),
            name=f"castorcoder-{job_id}",
            daemon=True,
        )
        monitor.start()
        return job.copy()

    def _monitor(self, job_id: str, proc: subprocess.Popen) -> None:
        try:
            code = proc.wait()
        except Exception:
            code = None
        with self._lock, self._file_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.status == "killed":
                job.exit_code = code
                job.ended_at = job.ended_at or _now()
                self._procs.pop(job_id, None)
                self._save()
                return
            job.exit_code = code
            job.status = "completed" if code == 0 else "failed"
            job.ended_at = _now()
            job.notified = False
            self._procs.pop(job_id, None)
            self._save()

    def refresh(self) -> None:
        """Update jobs that completed while no monitor thread was attached."""

        with self._lock, self._file_lock:
            changed = False
            for job in self._jobs.values():
                if job.status != "running":
                    continue
                proc = self._procs.get(job.id)
                if proc is not None:
                    code = proc.poll()
                    if code is None:
                        continue
                    job.exit_code = code
                    job.status = "completed" if code == 0 else "failed"
                    job.ended_at = _now()
                    job.notified = False
                    self._procs.pop(job.id, None)
                    changed = True
                elif not _pid_alive(job.pid):
                    job.status = "interrupted"
                    job.ended_at = job.ended_at or _now()
                    job.note = "process ended while the host was not attached"
                    job.notified = False
                    changed = True
            if changed:
                self._save()

    # ---- reads -------------------------------------------------------
    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(str(job_id))
            if job is None:
                return None
            self.refresh()
            return self._jobs[job_id].copy()

    def list(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self.refresh()
            jobs = sorted(
                self._jobs.values(),
                key=lambda item: item.started_at,
                reverse=True,
            )
            if limit:
                jobs = jobs[: max(1, int(limit))]
            return [job.as_dict() for job in jobs]

    def output(self, job_id: str, *, tail: int = 4_000) -> str:
        job = self.get(job_id)
        if job is None:
            return f"Error: unknown job {job_id}"
        path = Path(job.log_path) if job.log_path else self.root / f"{job.id}.log"
        try:
            data = path.read_bytes()
        except OSError:
            return "(no output yet)"
        text = data.decode(job.encoding or "utf-8", "replace")
        if len(text) > tail:
            text = "... (earlier output hidden) ...\n" + text[-tail:]
        return text.strip() or "(no output yet)"

    def summary(self) -> dict[str, Any]:
        with self._lock:
            self.refresh()
            jobs = list(self._jobs.values())
        return {
            "total": len(jobs),
            "running": sum(1 for job in jobs if job.status == "running"),
            "completed": sum(1 for job in jobs if job.status == "completed"),
            "failed": sum(1 for job in jobs if job.status == "failed"),
            "interrupted": sum(1 for job in jobs if job.status == "interrupted"),
            "jobs": [job.as_dict() for job in jobs[-5:]],
        }

    def render(self, limit: int = 10) -> str:
        jobs = self.list(limit=limit)
        if not jobs:
            return "No background jobs."
        lines = []
        for job in jobs:
            name = f" {job['name']}" if job.get("name") else ""
            lines.append(
                f"{job['id']}{name} [{job['status']}] {job['command']}"
                + (
                    f" (exit {job['exit_code']})"
                    if job.get("exit_code") is not None
                    else ""
                )
                + (f" - {job['note']}" if job.get("note") else "")
            )
        return "\n".join(lines)

    # ---- control -----------------------------------------------------
    def wait(self, job_id: str, timeout: float = 5.0) -> Job | None:
        with self._lock:
            proc = self._procs.get(str(job_id))
        if proc is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=max(0.0, min(float(timeout), 300.0)))
        self.refresh()
        return self.get(job_id)

    def kill(self, job_id: str) -> Job | None:
        with self._lock, self._file_lock:
            job = self._jobs.get(str(job_id))
            proc = self._procs.get(str(job_id))
            if job is None:
                return None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except (subprocess.TimeoutExpired, OSError):
                    with contextlib.suppress(OSError):
                        proc.kill()
                job.status = "killed"
                job.ended_at = _now()
                job.note = "killed by the agent"
                job.notified = False
                self._procs.pop(str(job_id), None)
                self._save()
            elif (
                job.status == "running"
                and job.pid
                and _terminate_pid(job.pid)
            ):
                job.status = "killed"
                job.ended_at = _now()
                job.note = "killed from another process"
                job.notified = False
                self._save()
            return job.copy()

    def pending_completed(self) -> list[dict[str, Any]]:
        """Return terminal jobs the agent has not acknowledged yet.

        Reading is deliberately separate from acknowledgement: the caller may
        fail before the model sees the result, in which case the same job must
        be offered again on the next turn.
        """

        with self._lock, self._file_lock:
            self.refresh()
            pending = [
                job
                for job in self._jobs.values()
                if job.status in {"completed", "failed", "killed", "interrupted"}
                and not job.notified
            ]
            return [
                {
                    **job.as_dict(),
                    "output_tail": self.output(job.id, tail=1_500),
                }
                for job in pending
            ]

    def ack_completed(self, job_ids: list[str]) -> int:
        """Mark terminal jobs as delivered after a successful model response."""

        with self._lock, self._file_lock:
            changed = 0
            wanted = set(job_ids)
            for job in self._jobs.values():
                if job.id in wanted and not job.notified:
                    job.notified = True
                    changed += 1
            if changed:
                self._save()
            return changed

    def drain_completed(self) -> list[dict[str, Any]]:
        """Compatibility helper: return pending jobs and mark them seen at once."""

        pending = self.pending_completed()
        if pending:
            self.ack_completed([str(item["id"]) for item in pending])
        return pending


def load_job_snapshot(workspace_root: str | Path) -> dict[str, Any]:
    """Read-only snapshot for the dashboard, without starting monitors."""

    manager = BackgroundJobManager(workspace_root)
    manager.refresh()
    return manager.summary()
