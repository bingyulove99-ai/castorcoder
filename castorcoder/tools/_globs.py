"""One glob implementation shared by ``glob`` and ``grep``.

``pathlib.PurePath.match`` treats ``**`` as a single path component, so
``stale_dir/**/*`` does not match ``stale_dir/a.txt`` and ``src/**/*.ts`` does
not match ``src/a.ts``.  Models write those patterns constantly, get an empty
result, and spend rounds guessing.  The translator below gives ``**`` its usual
meaning: zero or more whole path segments.
"""

from __future__ import annotations

import fnmatch
import re
from functools import lru_cache


def _segment_regex(segment: str) -> str:
    # fnmatch.translate returns ``(?s:...)\Z``; keep only the body.
    translated = fnmatch.translate(segment)
    if translated.startswith("(?s:"):
        translated = translated[4:]
    if translated.endswith(r")\Z"):
        translated = translated[:-3]
    return translated


@lru_cache(maxsize=256)
def compile_glob(pattern: str) -> re.Pattern[str] | None:
    """Compile a POSIX glob where ``**`` spans zero or more directories."""

    pattern = (pattern or "").strip().replace("\\", "/")
    if pattern.startswith("./"):
        pattern = pattern[2:]
    if not pattern:
        return None
    segments = pattern.split("/")
    pieces: list[str] = []
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == "**":
            pieces.append(".*" if last else "(?:[^/]+/)*")
            continue
        pieces.append(_segment_regex(segment))
        if not last:
            pieces.append("/")
    try:
        return re.compile(r"^" + "".join(pieces) + r"$")
    except re.error:
        return None


def glob_match(relative: str, name: str, pattern: str) -> bool:
    """Match a workspace-relative POSIX path against a user glob.

    A pattern without a slash (``*.py``) matches the basename at any depth,
    which is what callers expect from ``include`` filters.
    """

    relative = (relative or "").replace("\\", "/")
    pattern = (pattern or "").strip().replace("\\", "/")
    if not pattern:
        return False
    if "/" not in pattern and "**" not in pattern:
        return fnmatch.fnmatchcase(name, pattern)
    regex = compile_glob(pattern)
    if regex is None:
        return fnmatch.fnmatchcase(relative, pattern)
    if regex.match(relative):
        return True
    # A caller may pass ``src/*.py`` plus a path prefix that already starts at
    # ``src``; also try the pattern against the bare name for convenience.
    if "/" not in pattern:
        return fnmatch.fnmatchcase(name, pattern)
    return False
