"""Versioned, atomic session persistence with legacy discovery."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .paths import home as _home

SESSIONS_DIR = _home() / "sessions"
LEGACY_SESSIONS_DIR = SESSIONS_DIR
LEGACY_SESSIONS_DIRS = (SESSIONS_DIR,)
SCHEMA_VERSION = 3
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LAST_POINTER = "last_session.json"
# A journal is an in-flight checkpoint, not a finished session.  It is written
# while a turn runs so a closed terminal or a killed process still leaves the
# partial conversation behind.  The suffix keeps it out of the session glob.
JOURNAL_SUFFIX = ".journal.json"
INTERRUPTED_NOTE = (
    "The previous run was interrupted before it finished. The partial history "
    "was restored, including tool calls that never returned. Inspect the "
    "workspace state before repeating an action, then continue the task."
)


def new_session_id() -> str:
    return f"session_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _workspace_key(workspace: str | Path | None) -> str:
    if not workspace:
        return "default"
    try:
        resolved = str(Path(workspace).expanduser().resolve())
    except OSError:
        resolved = str(workspace)
    if os.name == "nt":
        resolved = resolved.lower()
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:16]


def _normalize_session_id(session_id: str | None) -> str:
    if not session_id:
        return new_session_id()
    name = session_id.strip().replace("\\", "/").split("/")[-1]
    name = _SAFE_SESSION_RE.sub("-", name).strip(".-_")
    return name or _normalize_session_id(None)


def _session_path(session_id: str, root: Path | None = None) -> Path:
    root = root or SESSIONS_DIR
    path = (root / f"{_normalize_session_id(session_id)}.json").resolve()
    if path.parent != root.resolve():
        raise ValueError("Invalid session id")
    return path


def _get_candidate_dirs() -> list[Path]:
    dirs = [SESSIONS_DIR]
    cwd_dir = Path.cwd() / ".castorcoder" / "sessions"
    if cwd_dir != SESSIONS_DIR:
        dirs.append(cwd_dir)
    import tempfile
    tmp_dir = Path(tempfile.gettempdir()) / "castorcoder" / "sessions"
    if tmp_dir not in dirs:
        dirs.append(tmp_dir)
    return dirs


def _get_sessions_dir() -> Path:
    try:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        return SESSIONS_DIR
    except OSError:
        fallback = Path.cwd() / ".castorcoder" / "sessions"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        except OSError:
            import tempfile
            tmp = Path(tempfile.gettempdir()) / "castorcoder" / "sessions"
            with contextlib.suppress(OSError):
                tmp.mkdir(parents=True, exist_ok=True)
            return tmp


def _atomic_write_json(path: Path, data: dict[str, Any]) -> bool:
    """Write ``data`` atomically; a killed process never leaves half a file."""

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
        return True
    except OSError:
        return False


def _journal_path(session_id: str, root: Path | None = None) -> Path:
    root = root or _get_sessions_dir()
    normalized = _normalize_session_id(session_id)
    path = (root / f"{normalized}{JOURNAL_SUFFIX}").resolve()
    if path.parent != root.resolve():
        raise ValueError("Invalid session id")
    return path


def write_journal(
    messages: list[dict],
    model: str,
    session_id: str,
    *,
    workspace: str | Path | None = None,
    run_id: str = "",
    status: str = "running",
    metadata: dict[str, Any] | None = None,
) -> str:
    """Checkpoint an in-flight turn and return the sanitized session id.

    The journal stores the live message list (including the user prompt and
    any assistant tool calls whose results have not arrived yet).  It is
    rewritten atomically as the run progresses, so closing the terminal in
    the middle of a turn no longer loses the context.
    """

    session_id = _normalize_session_id(session_id)
    payload = dict(metadata or {})
    payload.update({
        "workspace": str(Path(workspace).expanduser().resolve()) if workspace else "",
        "run_id": run_id,
        "status": status,
    })
    data = {
        "schema_version": SCHEMA_VERSION,
        "id": session_id,
        "model": model,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "saved_at_ts": time.time(),
        "messages": _without_empty_assistant_tail(messages),
        "metadata": payload,
    }
    _atomic_write_json(_journal_path(session_id), data)
    return session_id


def load_journal(session_id: str) -> dict[str, Any] | None:
    for candidate in _get_candidate_dirs():
        try:
            path = _journal_path(session_id, candidate)
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("messages"), list) and isinstance(data.get("model"), str):
                return data
        except (ValueError, OSError, json.JSONDecodeError):
            continue
    return None


def clear_journal(session_id: str) -> bool:
    deleted = False
    for candidate in _get_candidate_dirs():
        try:
            path = _journal_path(session_id, candidate)
            if path.exists():
                path.unlink()
                deleted = True
        except (ValueError, OSError):
            continue
    return deleted


def journal_summary(data: dict[str, Any], path: Path | None = None) -> dict[str, Any] | None:
    """Shape journal data like a saved-session list entry."""

    messages = data.get("messages")
    if not isinstance(messages, list):
        return None
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    # An interrupted checkpoint is identified by the turn it was in, so show
    # the newest prompt rather than the first one from the conversation.
    preview = next(
        (
            str(message.get("content", ""))[:80]
            for message in reversed(messages)
            if message.get("role") == "user" and message.get("content")
        ),
        "",
    )
    status = str(metadata.get("status") or "interrupted")
    receipt = metadata.get("receipt") if isinstance(metadata.get("receipt"), dict) else {}
    return {
        "id": data.get("id") or (path.stem[: -len(".journal")] if path else "session"),
        "model": data.get("model", "?"),
        "saved_at": data.get("saved_at", "?"),
        "preview": preview,
        "schema_version": data.get("schema_version", SCHEMA_VERSION),
        "workspace": metadata.get("workspace", ""),
        "turns": sum(1 for m in messages if m.get("role") == "user"),
        "saved_at_ts": float(
            data.get("saved_at_ts") or (path.stat().st_mtime if path else time.time())
        ),
        "interrupted": status != "complete",
        "run_status": status,
        "prompt_tokens": int(receipt.get("prompt_tokens") or 0),
        "completion_tokens": int(receipt.get("completion_tokens") or 0),
    }


def list_journals(
    limit: int = 20, workspace: str | Path | None = None
) -> list[dict[str, Any]]:
    """In-flight or interrupted checkpoints, newest first."""

    wanted = _workspace_key(workspace) if workspace else None
    found: dict[str, dict[str, Any]] = {}
    for directory in _get_candidate_dirs():
        if not directory.is_dir():
            continue
        for path in directory.glob(f"*{JOURNAL_SUFFIX}"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                item = journal_summary(data, path)
                if item is None:
                    continue
                item["_workspace_key"] = (
                    _workspace_key(item["workspace"]) if item["workspace"] else "legacy"
                )
                if wanted is None or item["_workspace_key"] == wanted:
                    previous = found.get(item["id"])
                    if previous is None or item["saved_at_ts"] > previous["saved_at_ts"]:
                        found[item["id"]] = item
            except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
                continue
    ordered = sorted(found.values(), key=lambda item: item["saved_at_ts"], reverse=True)
    for item in ordered:
        item.pop("_workspace_key", None)
    return ordered[:limit]


def latest_journal(workspace: str | Path | None = None) -> dict[str, Any] | None:
    journals = list_journals(limit=1, workspace=workspace)
    return journals[0] if journals else None


def repair_interrupted_messages(messages: list[dict]) -> list[dict]:
    """Make a partially persisted turn valid for the next model call.

    A killed process can leave an assistant message with tool calls but no
    tool results.  OpenAI-compatible servers reject that shape, so missing
    results are filled with an explicit interruption note.  The note tells the
    model the truth: the call never returned, inspect the workspace first.
    """

    cleaned = [
        copy.deepcopy(message)
        for message in _without_empty_assistant_tail(list(messages))
        if isinstance(message, dict)
    ]
    answered = {
        str(message.get("tool_call_id"))
        for message in cleaned
        if message.get("role") == "tool" and message.get("tool_call_id")
    }
    pending: list[str] = []
    for message in reversed(cleaned):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            for call in message.get("tool_calls") or []:
                call_id = str(call.get("id") or "") if isinstance(call, dict) else ""
                if call_id and call_id not in answered:
                    pending.append(call_id)
            break
    for call_id in pending:
        cleaned.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": (
                "[Interrupted before this tool returned. The result may or may "
                "not exist; inspect the workspace before retrying.]"
            ),
        })
    while cleaned and cleaned[0].get("role") == "tool":
        cleaned.pop(0)
    return cleaned


def _without_empty_assistant_tail(messages: list[dict]) -> list[dict]:
    """Drop trailing empty assistant messages from a saved conversation.

    Older builds treated a reasoning-only truncation as a final answer and
    persisted an assistant message with ``content: None``.  Such a message is
    useless when resumed and can confuse strict OpenAI-compatible servers.
    """

    cleaned = list(messages)
    while cleaned:
        last = cleaned[-1]
        if (
            last.get("role") == "assistant"
            and not last.get("tool_calls")
            and not str(last.get("content") or "").strip()
        ):
            cleaned.pop()
        else:
            break
    return cleaned


def save_session(
    messages: list[dict],
    model: str,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tree: dict[str, Any] | None = None,
) -> str:
    """Atomically save a session and return its sanitized identifier."""

    sessions_dir = _get_sessions_dir()
    session_id = _normalize_session_id(session_id)
    data = {
        "schema_version": SCHEMA_VERSION,
        "id": session_id,
        "model": model,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "saved_at_ts": time.time(),
        "messages": _without_empty_assistant_tail(messages),
        "metadata": metadata or {},
    }
    # Node messages are stored verbatim: trimming a turn's tail here would
    # desynchronise a branch from the flat ``messages`` list, which only trims
    # the very end of the conversation.
    if isinstance(tree, dict):
        data["tree"] = tree
    path = _session_path(session_id, root=sessions_dir)
    try:
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass
    return session_id


def load_session_data(session_id: str) -> dict[str, Any] | None:
    for candidate in _get_candidate_dirs():
        try:
            path = _session_path(session_id, candidate)
            if not path.is_file():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("messages"), list) and isinstance(data.get("model"), str):
                return data
        except (ValueError, OSError, json.JSONDecodeError):
            continue
    return None


def load_session(session_id: str) -> tuple[list[dict], str] | None:
    data = load_session_data(session_id)
    if not data:
        return None
    return (_without_empty_assistant_tail(data["messages"]), data["model"])


def list_sessions(limit: int = 20, workspace: str | Path | None = None) -> list[dict]:
    """List saved sessions and interrupted checkpoints, newest first.

    A journal with more recent content than its saved counterpart replaces the
    saved entry in the list; this is what lets ``castorcoder -c`` and the
    picker find a conversation whose last turn was killed halfway through.
    """

    sessions: dict[str, dict] = {}
    wanted = _workspace_key(workspace) if workspace else None
    for directory in _get_candidate_dirs():
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            if path.name == _LAST_POINTER or path.name.endswith(JOURNAL_SUFFIX):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                messages = data.get("messages") if isinstance(data.get("messages"), list) else []
                preview = next(
                    (
                        str(message.get("content", ""))[:80]
                        for message in messages
                        if message.get("role") == "user" and message.get("content")
                    ),
                    "",
                )
                metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
                receipt = (
                    metadata.get("receipt")
                    if isinstance(metadata.get("receipt"), dict)
                    else {}
                )
                item = {
                    "id": data.get("id", path.stem),
                    "model": data.get("model", "?"),
                    "saved_at": data.get("saved_at", "?"),
                    "preview": preview,
                    "schema_version": data.get("schema_version", 1),
                    "workspace": metadata.get("workspace", ""),
                    "turns": sum(1 for m in messages if m.get("role") == "user"),
                    "saved_at_ts": float(data.get("saved_at_ts") or path.stat().st_mtime),
                    "interrupted": False,
                    "prompt_tokens": int(receipt.get("prompt_tokens") or 0),
                    "completion_tokens": int(receipt.get("completion_tokens") or 0),
                }
                item["_workspace_key"] = _workspace_key(item["workspace"]) if item["workspace"] else "legacy"
                if wanted is None or item["_workspace_key"] == wanted:
                    sessions[item["id"]] = item
            except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
                continue

    # Merge in-flight journals; a newer checkpoint wins over the last save.
    for item in list_journals(limit=200, workspace=workspace):
        existing = sessions.get(item["id"])
        # Coarse clocks (e.g. Windows) can give both writes the same tick; an
        # existing journal means the turn never finished, so it wins the tie.
        if existing is None or item["saved_at_ts"] >= existing["saved_at_ts"]:
            sessions[item["id"]] = item

    ordered = sorted(sessions.values(), key=lambda item: item["saved_at_ts"], reverse=True)
    for item in ordered:
        item.pop("_workspace_key", None)
    return ordered[:limit]


def _pointer_path() -> Path:
    return _get_sessions_dir() / _LAST_POINTER


def mark_last_session(workspace: str | Path | None, session_id: str) -> None:
    """Remember which session this workspace should resume by default."""

    path = _pointer_path()
    key = _workspace_key(workspace)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if not isinstance(data, dict):
            data = {}
    except (OSError, json.JSONDecodeError):
        data = {}
    data[key] = {
        "id": _normalize_session_id(session_id),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "workspace": str(Path(workspace).expanduser().resolve()) if workspace else "",
    }
    try:
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass


def latest_session(workspace: str | Path | None = None) -> dict | None:
    """The workspace's newest session or in-flight checkpoint."""

    pointer_item: dict | None = None
    if workspace:
        try:
            data = json.loads(_pointer_path().read_text(encoding="utf-8"))
            entry = data.get(_workspace_key(workspace)) if isinstance(data, dict) else None
            if isinstance(entry, dict) and entry.get("id"):
                journal = load_journal(entry["id"])
                loaded = load_session_data(entry["id"])
                if journal is not None and (
                    loaded is None
                    or float(journal.get("saved_at_ts") or 0)
                    >= float(loaded.get("saved_at_ts") or 0)
                ):
                    item = journal_summary(journal)
                    if item is not None:
                        pointer_item = item
                if loaded and pointer_item is None:
                    metadata = loaded.get("metadata") if isinstance(loaded.get("metadata"), dict) else {}
                    pointer_item = {
                        "id": entry["id"],
                        "model": loaded.get("model", "?"),
                        "saved_at": loaded.get("saved_at", "?"),
                        "preview": next(
                            (
                                str(m.get("content", ""))[:80]
                                for m in loaded.get("messages", [])
                                if m.get("role") == "user" and m.get("content")
                            ),
                            "",
                        ),
                        "workspace": metadata.get("workspace", ""),
                        "saved_at_ts": float(loaded.get("saved_at_ts") or 0),
                        "interrupted": False,
                    }
        except (OSError, json.JSONDecodeError, AttributeError, TypeError):
            pass

    # A first turn of a new session has no saved file yet; its journal is the
    # only record of the prompt, so compare it with the pointer target.
    journal_item = latest_journal(workspace)
    if journal_item is not None and (
        pointer_item is None
        or journal_item["saved_at_ts"] >= pointer_item.get("saved_at_ts", 0)
    ):
        return journal_item
    if pointer_item is not None:
        return pointer_item

    scoped = list_sessions(limit=1, workspace=workspace)
    if scoped:
        return scoped[0]
    if workspace:
        # No session recorded for this directory: do not resume an unrelated
        # project's conversation.
        return None
    recent = list_sessions(limit=1)
    return recent[0] if recent else None


def delete_session(session_id: str) -> bool:
    deleted = False
    for candidate in _get_candidate_dirs():
        try:
            path = _session_path(session_id, candidate)
            if path.exists():
                path.unlink()
                deleted = True
        except (ValueError, OSError):
            continue
    return deleted
