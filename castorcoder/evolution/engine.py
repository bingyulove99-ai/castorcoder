"""Self-evolution orchestration: signals -> reflection -> curated playbook."""

from __future__ import annotations

from pathlib import Path

from .models import EvolutionOutcome, PlaybookContext
from .playbook import PlaybookStore
from .reflector import Reflector
from .signals import RunSignals, extract_signals

EVOLUTION_MODES = ("off", "observe", "auto")


class EvolutionEngine:
    """Bounded self-evolution of prompt-level strategy, never source code.

    ``observe`` records episodes and proposals for human review; ``auto``
    promotes gate-passed lessons into the playbook with a versioned snapshot.
    Both modes mirror promoted lessons into procedural memory.  Failures are
    contained: a broken evolution cycle never changes a run's outcome.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        mode: str = "observe",
        memory_store=None,
        budget_chars: int = 1200,
    ) -> None:
        if mode not in EVOLUTION_MODES:
            raise ValueError(f"evolution mode must be one of {EVOLUTION_MODES}")
        self.root = Path(root).expanduser().resolve()
        self.mode = mode
        self.memory_store = memory_store
        self.budget_chars = max(200, int(budget_chars))
        self.store = PlaybookStore(self.root)
        self.reflector = Reflector()

    def set_mode(self, mode: str) -> None:
        if mode not in EVOLUTION_MODES:
            raise ValueError(f"evolution mode must be one of {EVOLUTION_MODES}")
        self.mode = mode

    def playbook_context(self, query: str) -> PlaybookContext:
        if self.mode == "off":
            return PlaybookContext()
        try:
            return self.store.render(query, budget_chars=self.budget_chars)
        except Exception:
            # Evolution is advisory; a broken playbook must never block a run.
            return PlaybookContext()

    def after_run(
        self,
        messages: list[dict],
        stats,
        *,
        prompt: str = "",
        changed_paths: list[str] | None = None,
        session_id: str = "",
        injected_ids: tuple[str, ...] | list[str] = (),
    ) -> EvolutionOutcome:
        if self.mode == "off":
            return EvolutionOutcome()
        try:
            signals = extract_signals(
                messages,
                stats,
                prompt,
                changed_paths=changed_paths,
                session_id=session_id,
            )
            recorded = self.store.record_episode(signals)
            outcome = EvolutionOutcome(episode_recorded=recorded)
            if injected_ids and recorded:
                retired, drafted = self.store.record_outcome(
                    list(injected_ids),
                    success=signals.clean_success,
                    failure=signals.failure(),
                )
                outcome.retired = len(retired)
                outcome.draft_paths = tuple(drafted)
            if recorded and signals.should_reflect():
                candidates = self.reflector.reflect(signals)
                result = self.store.curate(
                    candidates,
                    run_id=signals.run_id,
                    mode=self.mode,
                )
                self.store.mark_episode_reflected(signals.run_id)
                outcome.candidates = len(candidates)
                if self.mode == "observe":
                    outcome.proposals = result.added
                outcome.promotions = result.promoted
                self._mirror(result.promoted_lessons)
            return outcome
        except Exception as exc:
            return EvolutionOutcome(error=f"{type(exc).__name__}: {exc}")

    def reflect_recent(self, limit: int = 10) -> EvolutionOutcome:
        if self.mode == "off":
            return EvolutionOutcome()
        outcome = EvolutionOutcome()
        for row in self.store.episodes(limit=limit, unreflected_only=True):
            try:
                signals = RunSignals.from_dict(row)
            except (TypeError, ValueError):
                continue
            if not signals.should_reflect():
                self.store.mark_episode_reflected(signals.run_id)
                continue
            candidates = self.reflector.reflect(signals)
            result = self.store.curate(
                candidates,
                run_id=signals.run_id,
                mode=self.mode,
            )
            self.store.mark_episode_reflected(signals.run_id)
            self._mirror(result.promoted_lessons)
            outcome.episode_recorded = True
            outcome.candidates += len(candidates)
            if self.mode == "observe":
                outcome.proposals += result.added
            outcome.promotions += result.promoted
        return outcome

    def promote(self, lesson_id: str):
        lesson = self.store.promote(lesson_id)
        if lesson is not None:
            self._mirror((lesson,))
        return lesson

    def reject(self, lesson_id: str) -> bool:
        return self.store.reject(lesson_id)

    def rollback(self, version: int | str | None = None) -> int:
        return self.store.rollback(version)

    def status(self) -> dict[str, object]:
        stats = self.store.stats()
        stats.update(
            {
                "enabled": self.mode != "off",
                "mode": self.mode,
                "budget_chars": self.budget_chars,
                "drafts": self.store.drafts(),
            }
        )
        return stats

    def _mirror(self, lessons) -> None:
        if self.memory_store is None:
            return
        for lesson in lessons:
            try:
                self.memory_store.add(
                    lesson.content,
                    kind="lesson",
                    source=f"evolution:{lesson.id}",
                    confidence=lesson.confidence,
                    layer="procedural",
                    importance=0.65,
                )
            except Exception:
                continue
