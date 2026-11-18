"""Self-evolution: outcome signals, reflection and a versioned playbook."""

from .engine import EVOLUTION_MODES, EvolutionEngine
from .models import (
    LESSON_CATEGORIES,
    EvolutionOutcome,
    Lesson,
    LessonCandidate,
    PlaybookContext,
)
from .playbook import PlaybookStore
from .reflector import Reflector
from .signals import RunSignals, extract_signals

__all__ = [
    "EVOLUTION_MODES",
    "EvolutionEngine",
    "EvolutionOutcome",
    "LESSON_CATEGORIES",
    "Lesson",
    "LessonCandidate",
    "PlaybookContext",
    "PlaybookStore",
    "Reflector",
    "RunSignals",
    "extract_signals",
]
