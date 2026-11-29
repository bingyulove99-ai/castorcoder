"""Deterministic outcome signals extracted from one finished run.

Signals are the Reflector's input.  They deliberately use only local evidence
(stop reason, tool sequence, error lines, user corrections) so reflection works
offline and never needs a second model call.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from ..executor import redact_secrets

_TOKEN = re.compile(r"[A-Za-z0-9_]+|[一-鿿]+")
_VERIFY = re.compile(
    r"(?i)\b(?:pytest|unittest|ruff|mypy|pyright|tox|nox|"
    r"npm\s+(?:test|run\s+(?:test|lint|typecheck))|pnpm\s+test|"
    r"yarn\s+test|cargo\s+(?:test|check|clippy)|go\s+test|"
    r"dotnet\s+test|make\s+test|mvn\s+test|gradle\s+test)\b"
)
_CORRECTION = re.compile(
    r"(?i)^\s*(?:no[,!.\s]|nope\b|wrong\b|incorrect\b|actually\b|instead\b|"
    r"that'?s\s+not|not\s+what\s+i)"
    r"|不对|不是|错了|不要这样|重新来|应该是|改成"
)
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your",
    "you", "please", "then", "than", "have", "has", "are", "was", "were",
    "will", "would", "should", "could", "can", "but", "not", "all", "any",
    "run", "make", "use", "using", "add", "fix", "update", "change", "file",
}
_FAILURE_STOPS = {
    "loop_guard",
    "tool_errors",
    "max_rounds",
    "error",
    "empty_response",
}


@dataclass(frozen=True)
class RunSignals:
    run_id: str
    session_id: str = ""
    prompt: str = ""
    stop_reason: str = "completed"
    rounds: int = 0
    tool_calls: int = 0
    tool_failures: int = 0
    loop_guard: bool = False
    tool_errors: bool = False
    max_rounds: bool = False
    empty_response: bool = False
    user_correction: bool = False
    verification_ran: bool = False
    clean_success: bool = False
    tool_sequence: tuple[str, ...] = ()
    error_snippets: tuple[str, ...] = ()
    task_keywords: tuple[str, ...] = ()
    changed_paths: tuple[str, ...] = ()
    created_at: float = field(default_factory=time.time)

    def failure(self) -> bool:
        return self.stop_reason in _FAILURE_STOPS

    def should_reflect(self) -> bool:
        if self.failure() or self.user_correction:
            return True
        return self.clean_success and self.tool_calls >= 2

    def as_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "prompt": self.prompt,
            "stop_reason": self.stop_reason,
            "rounds": self.rounds,
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "loop_guard": self.loop_guard,
            "tool_errors": self.tool_errors,
            "max_rounds": self.max_rounds,
            "empty_response": self.empty_response,
            "user_correction": self.user_correction,
            "verification_ran": self.verification_ran,
            "clean_success": self.clean_success,
            "tool_sequence": list(self.tool_sequence),
            "error_snippets": list(self.error_snippets),
            "task_keywords": list(self.task_keywords),
            "changed_paths": list(self.changed_paths),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunSignals:
        return cls(
            run_id=str(data.get("run_id") or ""),
            session_id=str(data.get("session_id") or ""),
            prompt=str(data.get("prompt") or ""),
            stop_reason=str(data.get("stop_reason") or "completed"),
            rounds=int(data.get("rounds", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_failures=int(data.get("tool_failures", 0)),
            loop_guard=bool(data.get("loop_guard")),
            tool_errors=bool(data.get("tool_errors")),
            max_rounds=bool(data.get("max_rounds")),
            empty_response=bool(data.get("empty_response")),
            user_correction=bool(data.get("user_correction")),
            verification_ran=bool(data.get("verification_ran")),
            clean_success=bool(data.get("clean_success")),
            tool_sequence=tuple(data.get("tool_sequence") or ()),
            error_snippets=tuple(data.get("error_snippets") or ()),
            task_keywords=tuple(data.get("task_keywords") or ()),
            changed_paths=tuple(data.get("changed_paths") or ()),
            created_at=float(data.get("created_at", time.time())),
        )


def extract_signals(
    messages: list[dict],
    stats,
    prompt: str = "",
    *,
    changed_paths: list[str] | None = None,
    session_id: str = "",
) -> RunSignals:
    """Build signals from this run's message slice and its statistics."""

    stop_reason = str(getattr(stats, "stop_reason", "completed") or "completed")
    sequence: list[str] = []
    verification = False
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name, arguments = _call_parts(call)
            if not name:
                continue
            sequence.append(name)
            if name == "bash" and _VERIFY.search(arguments):
                verification = True
    if not verification:
        verification = any(
            _VERIFY.search(name) for name in sequence
        )

    errors: list[str] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        text = str(message.get("content") or "")
        for line in text.splitlines():
            clean = line.strip()
            if clean.lower().startswith(("error:", "blocked:", "sub-agent error:")):
                snippet = redact_secrets(re.sub(r"\s+", " ", clean))[:180]
                if snippet not in errors:
                    errors.append(snippet)
            if len(errors) >= 3:
                break
        if len(errors) >= 3:
            break

    correction = any(
        message.get("role") == "user"
        and _CORRECTION.search(str(message.get("content") or ""))
        for message in messages
    )
    tool_calls = int(getattr(stats, "tool_calls", 0) or 0)
    tool_failures = int(getattr(stats, "tool_failures", 0) or 0)
    clean_success = (
        stop_reason == "completed" and tool_failures == 0 and verification and tool_calls > 0
    )
    compact_sequence = _compress_sequence(sequence)
    clean_prompt = redact_secrets(" ".join(str(prompt or "").split())[:500])
    return RunSignals(
        run_id=str(getattr(stats, "run_id", "") or ""),
        session_id=session_id or str(getattr(stats, "session_id", "") or ""),
        prompt=clean_prompt,
        stop_reason=stop_reason,
        rounds=int(getattr(stats, "rounds", 0) or 0),
        tool_calls=tool_calls,
        tool_failures=tool_failures,
        loop_guard=stop_reason == "loop_guard",
        tool_errors=(
            bool(errors)
            or tool_failures > 0
            or stop_reason in {"tool_errors", "tool_arguments"}
        ),
        max_rounds=stop_reason == "max_rounds",
        empty_response=stop_reason == "empty_response",
        user_correction=correction,
        verification_ran=verification,
        clean_success=clean_success,
        tool_sequence=tuple(compact_sequence),
        error_snippets=tuple(errors),
        task_keywords=_keywords(clean_prompt),
        changed_paths=tuple((changed_paths or [])[:10]),
    )


def _call_parts(call) -> tuple[str, str]:
    if isinstance(call, dict):
        function = call.get("function") or {}
        return (
            str(function.get("name") or call.get("name") or ""),
            str(function.get("arguments") or ""),
        )
    return str(getattr(call, "name", "") or ""), str(getattr(call, "arguments", "") or "")


def _compress_sequence(sequence: list[str]) -> list[str]:
    compact: list[str] = []
    for name in sequence:
        if compact and compact[-1] == name:
            continue
        compact.append(name)
        if len(compact) >= 6:
            break
    return compact


def _keywords(text: str, limit: int = 6) -> tuple[str, ...]:
    found: list[str] = []
    for token in _TOKEN.findall(str(text or "")):
        lowered = token.lower()
        if len(lowered) < 3 and not re.search(r"[一-鿿]", lowered):
            continue
        if lowered in _STOPWORDS or lowered.isdigit():
            continue
        if lowered not in found:
            found.append(lowered)
        if len(found) >= limit:
            break
    return tuple(found)
