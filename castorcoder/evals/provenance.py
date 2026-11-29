"""Reproducibility manifests for evaluation runs.

A score is only meaningful next to the exact data, harness and model that
produced it.  The manifest records content hashes (suite, datasets, fixtures,
harness source), runtime details, sampling parameters, and a redacted model
configuration.  It deliberately never stores API keys, bearer tokens, or raw
environment dumps.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .models import EvalSuite, EvalTask

SCHEMA_VERSION = "2.0"
_HASH_CHUNK = 1024 * 1024
_IGNORED_PARTS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".tmp",
    "node_modules",
    ".mypy_cache",
    "dist",
    "build",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path, *, limit: int = 2_000) -> str | None:
    """Hash relative paths and file contents under ``root``.

    Returns ``None`` above ``limit`` files so pointing a task at a whole
    repository does not turn every eval run into a full-disk checksum.
    """

    root = Path(root)
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    files = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _IGNORED_PARTS for part in path.relative_to(root).parts):
            continue
        files += 1
        if files > limit:
            return None
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(sha256_file(path).encode("ascii"))
        except OSError:
            digest.update(b"unreadable")
        digest.update(b"\n")
    return digest.hexdigest()


def _safe_base_url(value: str | None) -> str:
    if not value:
        return ""
    try:
        parsed = urllib.parse.urlsplit(value)
    except ValueError:
        return "[invalid]"
    if not parsed.scheme or not parsed.hostname:
        return "[local]"
    host = parsed.hostname
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return f"{parsed.scheme}://{host}"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
    except Exception:
        return "unknown"


def _git_commit(root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = (proc.stdout or "").strip()
    return commit if proc.returncode == 0 and commit else None


def _harness_digest(repo_root: Path) -> str:
    digest = hashlib.sha256()
    candidates = sorted((repo_root / "castorcoder" / "evals").glob("*.py"))
    for relative in (
        "castorcoder/agent.py",
        "castorcoder/llm.py",
        "castorcoder/prompt.py",
        "castorcoder/context.py",
        "castorcoder/executor.py",
        "pyproject.toml",
    ):
        candidate = repo_root / relative
        if candidate.is_file():
            candidates.append(candidate)
    for path in candidates:
        try:
            digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
            digest.update(sha256_file(path).encode("ascii"))
        except OSError:
            continue
    return digest.hexdigest()


def dataset_fingerprints(suite: EvalSuite) -> dict[str, dict[str, Any]]:
    fingerprints: dict[str, dict[str, Any]] = {}
    for task in suite.tasks:
        if not task.dataset_file:
            continue
        path = Path(task.dataset_file)
        key = task.dataset or path.name
        if key in fingerprints:
            continue
        fingerprints[key] = {
            "path": str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
            "bytes": path.stat().st_size if path.is_file() else 0,
        }
    return fingerprints


def fixture_fingerprints(suite: EvalSuite) -> dict[str, dict[str, Any]]:
    fingerprints: dict[str, dict[str, Any]] = {}
    for task in suite.tasks:
        if not task.fixture_path or not task.fixture_path.is_dir():
            continue
        name = task.fixture or task.id
        if name in fingerprints or name == ".":
            continue
        fingerprints[name] = {
            "path": str(task.fixture_path),
            "sha256": tree_digest(task.fixture_path),
        }
    return fingerprints


def redacted_model_config(config: Any = None, options: Any = None) -> dict[str, Any]:
    """Model settings without the credential or query string."""

    env_model = os.getenv("CASTORCODER_MODEL", "")
    model = str(getattr(config, "model", "") or env_model or "scripted")
    return {
        "model": model,
        "base_url": _safe_base_url(getattr(config, "base_url", None)),
        "temperature": getattr(config, "temperature", None),
        "max_tokens": getattr(config, "max_tokens", None),
        "judge_model": os.getenv("CASTORCODER_EVAL_JUDGE_MODEL", "")
        or str(getattr(config, "eval_judge_model", "") or ""),
        "live": bool(getattr(options, "live", False)),
        "jobs": int(getattr(options, "jobs", 1) or 1),
        "infra_retries": int(getattr(options, "infra_retries", 0) or 0),
        "resume": bool(getattr(options, "resume", False)),
    }


def build_manifest(
    suite: EvalSuite,
    options: Any = None,
    *,
    config: Any = None,
    started_at: float | None = None,
    duration_ms: float = 0.0,
    command: str = "",
) -> dict[str, Any]:
    """Build the manifest written beside a report."""

    repo_root = suite.path.parents[2] if len(suite.path.parents) >= 3 else suite.path.parent
    if not (repo_root / "pyproject.toml").is_file():
        for parent in suite.path.parents:
            if (parent / "pyproject.toml").is_file():
                repo_root = parent
                break
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": {
            "name": suite.name,
            "path": str(suite.path),
            "sha256": sha256_file(suite.path) if suite.path.is_file() else None,
        },
        "harness_sha256": _harness_digest(repo_root),
        "datasets": dataset_fingerprints(suite),
        "fixtures": fixture_fingerprints(suite),
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cwd": str(Path.cwd()),
            "castorcoder_version": _package_version("castorcoder"),
            "openai_version": _package_version("openai"),
        },
        "model": redacted_model_config(config, options),
        "git_commit": _git_commit(repo_root),
        "started_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S",
            time.localtime(started_at if started_at is not None else time.time()),
        ),
        "duration_ms": round(float(duration_ms), 3),
        "command": command,
        "secrets_redacted": True,
    }
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(payload).hexdigest()
    return manifest


def write_manifest(manifest: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def contains_secret(manifest: dict[str, Any], secret: str) -> bool:
    """Test helper: prove a credential never reached the manifest."""

    if not secret:
        return False
    return secret in json.dumps(manifest, ensure_ascii=False)


def task_fingerprint(task: EvalTask) -> str:
    """Stable identity for caching and baseline alignment."""

    payload = {
        "id": task.id,
        "kind": task.kind,
        "prompt": task.prompt,
        "fixture": task.fixture,
        "verify": task.verify,
        "verifier": task.verifier,
        "dataset": task.dataset,
        "limit": task.limit,
        "offset": task.offset,
        "sample": task.sample,
        "seed": task.seed,
        "repeats": task.repeats,
        "max_rounds": task.max_rounds,
        "tags": task.tags,
        "fail_to_pass": task.fail_to_pass,
        "pass_to_pass": task.pass_to_pass,
        "process": task.process,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
