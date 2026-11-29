"""Multi-layer context compression with two selectable strategies.

Static mode (the default) keeps the original three fixed thresholds:
  1. tool_snip     - trim old tool outputs to a short preview at 50%
  2. summarize     - LLM summary of old turns at 70%
  3. hard_collapse - last resort at 90%

Dynamic mode adapts to the live context instead of fixed fractions:
  * it calibrates the token estimate against the provider's reported
    ``prompt_tokens`` after every model call;
  * it triggers at a budget watermark computed from the context window minus
    the room reserved for the reply;
  * it first shrinks tool output only as far as the budget requires, then
    falls back to a *rolling* summary that keeps the original task, the
    previous summary and a verbatim recent tail (head + tail compaction).
    Only newly evicted messages are summarised, so repeated compactions stay
    cheap and do not re-summarise the whole conversation.

Both strategies live behind :class:`ContextManager`; ``/compact-mode`` picks
one at runtime while ``/compact`` still compacts on demand.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm import LLM

STATIC = "static"
DYNAMIC = "dynamic"
COMPACTION_MODES = (STATIC, DYNAMIC)

_SUMMARY_MARKERS = (
    "[Context compressed - conversation summary]",
    "[Hard context reset]",
    "[Dynamic context compacted]",
)


def _approx_tokens(text: str) -> int:
    """Rough token count. ~3.5 chars/token for mixed en/zh content."""
    return len(text) // 3


def estimate_tokens(messages: list[dict]) -> int:
    total = 0
    for m in messages:
        if m.get("content"):
            total += _approx_tokens(m["content"])
        if m.get("tool_calls"):
            total += _approx_tokens(str(m["tool_calls"]))
    return total


def _message_tokens(message: dict) -> int:
    total = 0
    content = message.get("content")
    if isinstance(content, str):
        total += _approx_tokens(content)
    if message.get("tool_calls"):
        total += _approx_tokens(str(message["tool_calls"]))
    return max(1, total)


def _summary_body(text: str) -> str:
    """Return the payload of a summary message, or an empty string."""

    for marker in _SUMMARY_MARKERS:
        if text.startswith(marker):
            body = text[len(marker) :].lstrip("\n")
            if marker == "[Dynamic context compacted]":
                _, _, rolling = body.partition("Rolling summary:")
                if rolling:
                    rolling = rolling.split(
                        "\n\nOlder turns were summarised", 1
                    )[0]
                    return rolling.strip()
            return body
    return ""


class ContextManager:
    def __init__(
        self,
        max_tokens: int = 128_000,
        mode: str = STATIC,
        *,
        reserve_tokens: int | None = None,
        trigger_ratio: float = 0.82,
        target_ratio: float = 0.55,
    ):
        self.max_tokens = max_tokens
        self.mode = mode if mode in COMPACTION_MODES else STATIC
        # Static layer thresholds (fraction of max_tokens).  Kept exactly as
        # before so switching to dynamic is opt-in.
        self._snip_at = int(max_tokens * 0.50)    # 50% -> snip tool outputs
        self._summarize_at = int(max_tokens * 0.70)  # 70% -> LLM summarize
        self._collapse_at = int(max_tokens * 0.90)   # 90% -> hard collapse

        # Dynamic budget: leave room for the reply instead of filling the
        # whole window with history.
        if reserve_tokens is None:
            reserve_tokens = min(32_000, max(4_096, int(max_tokens * 0.15)))
        self._reserve_tokens = max(1_000, int(reserve_tokens))
        self._dynamic_budget = max(1_000, max_tokens - self._reserve_tokens)
        self._trigger_ratio = min(0.95, max(0.50, float(trigger_ratio)))
        self._target_ratio = min(0.80, max(0.25, float(target_ratio)))
        self._dynamic_trigger = int(self._dynamic_budget * self._trigger_ratio)
        self._dynamic_target = int(self._dynamic_budget * self._target_ratio)

        # Calibration lets the estimate track the provider's tokenizer and the
        # system prompt/tool schema overhead.
        self._calibration = 1.0
        self._rolling_summary = ""
        self.compactions = 0
        self.last_strategy = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_mode(self, mode: str) -> str:
        """Switch between ``static`` and ``dynamic``; returns the active mode."""

        if mode not in COMPACTION_MODES:
            raise ValueError(f"mode must be one of {', '.join(COMPACTION_MODES)}")
        self.mode = mode
        return self.mode

    def reset_summary(self) -> None:
        """Forget the rolling summary after a reset, rewind or session switch."""

        self._rolling_summary = ""

    def observe_usage(self, prompt_tokens: int, messages: list[dict]) -> None:
        """Calibrate the character-based estimate against real usage.

        Only dynamic mode consumes the calibration; static mode keeps its
        historical thresholds so existing sessions behave identically.
        """

        try:
            actual = int(prompt_tokens or 0)
        except (TypeError, ValueError):
            return
        estimated = estimate_tokens(messages)
        if actual <= 0 or estimated <= 0:
            return
        ratio = max(0.5, min(3.0, actual / estimated))
        self._calibration = self._calibration * 0.7 + ratio * 0.3

    def estimated_tokens(self, messages: list[dict]) -> int:
        """Current estimate in the active mode (calibrated when dynamic)."""

        raw = estimate_tokens(messages)
        if self.mode == DYNAMIC:
            return int(raw * self._calibration)
        return raw

    @property
    def calibration(self) -> float:
        """Learned ratio between real prompt tokens and the character estimate."""

        return self._calibration

    def describe(self) -> str:
        if self.mode == DYNAMIC:
            return (
                f"dynamic (trigger ~{self._dynamic_trigger:,} estimated tokens, "
                f"target ~{self._dynamic_target:,}, rolling summary, "
                f"{self.compactions} compaction(s))"
            )
        return (
            "static (tool snipping at 50%, summarisation at 70%, "
            f"hard collapse at 90% of {self.max_tokens:,} tokens)"
        )

    def maybe_compress(self, messages: list[dict], llm: LLM | None = None) -> bool:
        """Apply compression layers as needed. Returns True if any happened."""

        if self.mode == DYNAMIC:
            return self._dynamic_compress(messages, llm, force=False)

        current = estimate_tokens(messages)
        compressed = False

        # Layer 1: snip verbose tool outputs
        if current > self._snip_at and self._snip_tool_outputs(messages):
            compressed = True
            current = estimate_tokens(messages)

        # Layer 2: LLM-powered summarization of old turns
        if (
            current > self._summarize_at
            and len(messages) > 10
            and self._summarize_old(messages, llm, keep_recent=8)
        ):
            compressed = True
            current = estimate_tokens(messages)

        # Layer 3: hard collapse - last resort
        if current > self._collapse_at and len(messages) > 4:
            self._hard_collapse(messages, llm)
            compressed = True

        if compressed:
            self.compactions += 1
            self.last_strategy = "static_layers"
        return compressed

    def force_compress(
        self,
        messages: list[dict],
        llm: LLM | None = None,
        keep_recent: int = 4,
    ) -> bool:
        """Compact on explicit user request regardless of token thresholds.

        The last ``keep_recent`` messages are preserved verbatim (and never
        split in the middle of a tool call/result pair).
        """

        if self.mode == DYNAMIC:
            return self._dynamic_compress(
                messages, llm, force=True, keep_recent=keep_recent
            )

        if len(messages) <= 2:
            return self._snip_tool_outputs(messages)
        # Always leave at least one message in the tail so there is something
        # to summarise; ``_safe_split`` may move the boundary further left.
        keep_recent = max(2, min(keep_recent, len(messages) - 1))
        snipped = self._snip_tool_outputs(messages)
        if self._summarize_old(messages, llm, keep_recent=keep_recent):
            self.compactions += 1
            self.last_strategy = "static_summary"
            return True
        return snipped

    # ------------------------------------------------------------------
    # Dynamic strategy
    # ------------------------------------------------------------------

    def _dynamic_compress(
        self,
        messages: list[dict],
        llm: LLM | None,
        *,
        force: bool = False,
        keep_recent: int | None = 4,
    ) -> bool:
        if not messages:
            return False
        current = self.estimated_tokens(messages)
        if not force and current <= self._dynamic_trigger:
            return False
        if len(messages) <= 3:
            changed = self._snip_tool_outputs(messages)
            if changed:
                self.compactions += 1
                self.last_strategy = "tool_snip"
            return changed

        # Stage 1: spend the cheapest tokens first.  Shrink old tool output
        # only until the estimated context reaches the target watermark.
        shrunk = self._shrink_tool_outputs(messages, self._dynamic_target)
        if shrunk and not force and self.estimated_tokens(messages) <= self._dynamic_trigger:
            self.compactions += 1
            self.last_strategy = "budgeted_tool_shrink"
            return True

        # Stage 2: head + tail compaction with an incremental rolling summary.
        if force and keep_recent:
            keep_recent = max(2, min(int(keep_recent), len(messages) - 1))
            split = self._safe_split(messages, keep_recent)
        else:
            tail_budget = max(1_500, int(self._dynamic_budget * 0.35))
            split = self._token_split(messages, tail_budget)
        if split <= 0:
            if shrunk:
                self.compactions += 1
                self.last_strategy = "budgeted_tool_shrink"
                return True
            return False

        old = messages[:split]
        tail = messages[split:]
        anchor = self._task_anchor(messages)
        summary = self._rolling_summary_text(old, llm)
        block = self._format_summary(anchor, summary)

        messages.clear()
        messages.append({"role": "user", "content": block})
        messages.append({
            "role": "assistant",
            "content": (
                "Understood. I have the earlier context as a rolling summary "
                "and will continue from the recent messages below."
            ),
        })
        messages.extend(tail)
        self._rolling_summary = summary
        self.compactions += 1
        self.last_strategy = "rolling_summary"
        return True

    def _shrink_tool_outputs(self, messages: list[dict], target: int) -> int:
        """Shrink large, already-read tool results until ``target`` is met."""

        if self.estimated_tokens(messages) <= target:
            return 0
        boundary = -1
        for index, message in enumerate(messages):
            if message.get("role") == "assistant":
                boundary = index
        if boundary <= 0:
            return 0
        # Keep the newest round intact: the model has not read it yet.
        shrinkable = [
            message
            for message in messages[:boundary]
            if message.get("role") == "tool"
            and isinstance(message.get("content"), str)
            and len(message["content"]) > 800
        ]
        # Shrink the largest results first for the biggest saving per change.
        shrinkable.sort(key=lambda message: len(message["content"]), reverse=True)
        changed = 0
        for message in shrinkable:
            if self.estimated_tokens(messages) <= target:
                break
            content = message["content"]
            lines = content.splitlines()
            if len(lines) > 8:
                preview = "\n".join(lines[:5]) + (
                    f"\n... ({len(lines)} lines kept in the trace, preview only) ...\n"
                ) + "\n".join(lines[-3:])
            else:
                preview = content[:600] + (
                    f"\n... ({len(content):,} chars kept in the trace, preview only) ..."
                )
            message["content"] = preview
            changed += 1
        return changed

    def _token_split(self, messages: list[dict], tail_budget: int) -> int:
        """Choose a verbatim tail that fits ``tail_budget`` estimated tokens."""

        total = 0
        split = len(messages)
        for index in range(len(messages) - 1, -1, -1):
            total += _message_tokens(messages[index])
            if total > tail_budget and split < len(messages):
                break
            split = index
        # Never start the tail with an orphan tool result; pull the matching
        # assistant tool call into the tail with it.
        while split > 1 and messages[split].get("role") == "tool":
            split -= 1
        return split

    @staticmethod
    def _task_anchor(messages: list[dict]) -> str:
        for message in messages:
            if message.get("role") != "user":
                continue
            content = str(message.get("content") or "").strip()
            if not content or _summary_body(content):
                continue
            return content[:1_500]
        return ""

    def _previous_summary(self, messages: list[dict]) -> str:
        if self._rolling_summary:
            return self._rolling_summary
        if messages:
            content = str(messages[0].get("content") or "")
            return _summary_body(content)
        return ""

    def _rolling_summary_text(self, old: list[dict], llm: LLM | None) -> str:
        previous = self._previous_summary(old)
        flat = self._flatten(old)
        if llm:
            try:
                instruction = (
                    "Maintain a rolling summary of a coding-agent conversation. "
                    "Merge the previous summary with the newly evicted messages. "
                    "Preserve: the user's goal, decisions and their reasons, files "
                    "and symbols touched, commands run and their outcomes, errors "
                    "still unresolved, and the current task state. Drop: verbose "
                    "command output, code listings, and repeated back-and-forth. "
                    "Return only the updated summary."
                )
                payload = ""
                if previous:
                    payload += f"Previous summary:\n{previous[:8_000]}\n\n"
                payload += f"Newly evicted messages:\n{flat[:15_000]}"
                resp = llm.chat(
                    messages=[
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": payload},
                    ],
                )
                summary = (resp.content or "").strip()
                if summary:
                    return summary
            except Exception:
                pass
        extracted = self._extract_key_info(old)
        if previous and extracted:
            return f"{previous}\n\nNewly evicted details:\n{extracted}"
        return previous or extracted

    @staticmethod
    def _format_summary(anchor: str, summary: str) -> str:
        parts = ["[Dynamic context compacted]"]
        if anchor:
            parts.append(f"Original task: {anchor}")
        parts.append("")
        parts.append("Rolling summary:")
        parts.append(summary or "(no summary available)")
        parts.append("")
        parts.append(
            "Older turns were summarised incrementally; the messages below are "
            "verbatim and recent. Continue the original task from this state."
        )
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Static strategy helpers (unchanged behaviour)
    # ------------------------------------------------------------------

    @staticmethod
    def _snip_tool_outputs(messages: list[dict]) -> bool:
        """Layer 1: Truncate tool results over 1500 chars to their first/last lines.

        This mirrors Claude Code's HISTORY_SNIP which replaces old tool outputs
        with a one-line summary to reclaim context space.
        """
        changed = False
        for m in messages:
            if m.get("role") != "tool":
                continue
            content = m.get("content", "")
            if len(content) <= 1500:
                continue
            lines = content.splitlines()
            if len(lines) <= 6:
                continue
            # keep first 3 + last 3 lines
            snipped = (
                "\n".join(lines[:3])
                + f"\n... ({len(lines)} lines, snipped to save context) ...\n"
                + "\n".join(lines[-3:])
            )
            m["content"] = snipped
            changed = True
        return changed

    def _summarize_old(self, messages: list[dict], llm: LLM | None,
                       keep_recent: int = 8) -> bool:
        """Layer 2: Summarize old conversation, keep recent messages intact."""
        if len(messages) <= keep_recent:
            return False

        split = self._safe_split(messages, keep_recent)
        if split <= 0:
            return False
        old = messages[:split]
        tail = messages[split:]

        summary = self._get_summary(old, llm)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Context compressed - conversation summary]\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Got it, I have the context from our earlier conversation.",
        })
        messages.extend(tail)
        return True

    def _hard_collapse(self, messages: list[dict], llm: LLM | None):
        """Layer 3: Emergency compression. Keep only last 4 messages + summary."""
        split = self._safe_split(messages, 4 if len(messages) > 4 else 2)
        tail = messages[split:]
        summary = self._get_summary(messages[:split], llm)

        messages.clear()
        messages.append({
            "role": "user",
            "content": f"[Hard context reset]\n{summary}",
        })
        messages.append({
            "role": "assistant",
            "content": "Context restored. Continuing from where we left off.",
        })
        messages.extend(tail)

    @staticmethod
    def _safe_split(messages: list[dict], keep_recent: int) -> int:
        """Choose a tail boundary that never starts with an orphan tool result."""

        split = max(0, len(messages) - keep_recent)
        while split > 0 and messages[split].get("role") == "tool":
            split -= 1
        return split

    def _get_summary(self, messages: list[dict], llm: LLM | None) -> str:
        """Generate summary via LLM or fallback to extraction."""
        flat = self._flatten(messages)

        if llm:
            try:
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Compress this conversation into a brief summary. "
                                "Preserve: file paths edited, key decisions made, "
                                "errors encountered, current task state. "
                                "Drop: verbose command output, code listings, "
                                "redundant back-and-forth."
                            ),
                        },
                        {"role": "user", "content": flat[:15000]},
                    ],
                )
                return resp.content
            except Exception:
                pass

        # fallback: extract key lines
        return self._extract_key_info(messages)

    @staticmethod
    def _flatten(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "?")
            text = m.get("content", "") or ""
            if text:
                parts.append(f"[{role}] {text[:400]}")
        return "\n".join(parts)

    @staticmethod
    def _extract_key_info(messages: list[dict]) -> str:
        """Fallback: extract file paths, errors, and decisions without LLM."""
        import re
        files_seen = set()
        errors = []
        for m in messages:
            text = m.get("content", "") or ""
            # extract file paths
            for match in re.finditer(r'[\w./\-]+\.\w{1,5}', text):
                files_seen.add(match.group())
            # extract error lines
            for line in text.splitlines():
                if 'error' in line.lower() or 'Error' in line:
                    errors.append(line.strip()[:150])

        parts = []
        if files_seen:
            parts.append(f"Files touched: {', '.join(sorted(files_seen)[:20])}")
        if errors:
            parts.append(f"Errors seen: {'; '.join(errors[:5])}")
        return "\n".join(parts) or "(no extractable context)"
