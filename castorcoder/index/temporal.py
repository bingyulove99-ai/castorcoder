"""TimelyRAG-style temporal modelling for code retrieval.

TimelyRAG (Nam et al., Findings of EMNLP 2026) turns retrieval over constantly
amended documents into a two-stage problem:

1. a retriever-agnostic semantic/lexical first stage produces a candidate pool;
2. a second stage reranks it with

       score(Q, d) = (1 - alpha(Q)) * S(Q, d) + alpha(Q) * T(Q_T, D_T; d)

``T`` is 1 while the query time falls inside the candidate's effective
interval and decays with the distance to the nearest boundary.  ``alpha`` is
query-adaptive: a query with an explicit, fine-grained time cue leans harder on
temporal validity than a vague or timeless one.

This module adapts those ideas to a local code index:

* a chunk's effective interval is ``[valid_from, valid_to)`` where
  ``valid_from`` is the file mtime the content was indexed from and
  ``valid_to`` is the revision time that replaced it;
* queries may carry a time cue ("as of 2024-03-01", "上周", "before 2023-06"),
  or the caller may pass ``as_of`` explicitly;
* a document that did not exist yet at the query time is excluded, mirroring
  the paper's insertion-time causality constraint.

When a query has no temporal cue the weight is exactly zero, so ordinary
searches keep their previous ranking behaviour.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import datetime

GRANULARITY_YEAR = 0
GRANULARITY_MONTH = 1
GRANULARITY_DAY = 2
GRANULARITY_HOUR = 3

GRANULARITY_SECONDS = {
    GRANULARITY_YEAR: 365.0 * 86_400,
    GRANULARITY_MONTH: 30.0 * 86_400,
    GRANULARITY_DAY: 86_400.0,
    GRANULARITY_HOUR: 3_600.0,
}
GRANULARITY_LABELS = {
    GRANULARITY_YEAR: "year",
    GRANULARITY_MONTH: "month",
    GRANULARITY_DAY: "day",
    GRANULARITY_HOUR: "hour",
}

# Neutral compatibility for chunks without any temporal metadata (for example
# an index built before this feature existed).
NEUTRAL_TEMPORAL = 0.5

# alpha(Q) = sigmoid(_ALPHA_EXPLICIT * has_time + _ALPHA_GRANULARITY * gran/3
#                    + _ALPHA_BIAS)
# A day-precision "as of" query therefore lands around 0.37, a bare year
# around 0.23, and a query without any cue is special-cased to exactly 0.
_ALPHA_BIAS = -2.2
_ALPHA_EXPLICIT = 1.0
_ALPHA_GRANULARITY = 1.0

_ISO_DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})-(\d{1,2})-(\d{1,2})"
    r"(?:[ T](\d{1,2}):(\d{2}))?(?!\d)"
)
_ISO_MONTH = re.compile(r"(?<!\d)((?:19|20)\d{2})-(\d{1,2})(?![\d-])")
_SLASH_DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})/(\d{1,2})/(\d{1,2})(?!\d)"
)
_CHINESE_DATE = re.compile(
    r"((?:19|20)\d{2})\s*年\s*(?:(\d{1,2})\s*月\s*(?:(\d{1,2})\s*[日号])?)?"
)
_ENGLISH_YEAR = re.compile(
    r"\b(?:as\s+of|as\s+at|in|since|during|from|until|before|after|prior\s+to)"
    r"\s+((?:19|20)\d{2})(?!\d|[-/])",
    re.IGNORECASE,
)
_RELATIVE_EN = (
    (re.compile(r"\b(?:right\s+now|now|currently|today)\b", re.I), 0, GRANULARITY_DAY),
    (re.compile(r"\byesterday\b", re.I), 1, GRANULARITY_DAY),
    (re.compile(r"\blast\s+week\b", re.I), 7, GRANULARITY_DAY),
    (re.compile(r"\blast\s+month\b", re.I), 30, GRANULARITY_MONTH),
    (re.compile(r"\blast\s+year\b", re.I), 365, GRANULARITY_YEAR),
    (re.compile(r"\brecently\b", re.I), 7, GRANULARITY_DAY),
)
_RELATIVE_ZH = (
    (re.compile(r"现在|当前|目前|今天|今日"), 0, GRANULARITY_DAY),
    (re.compile(r"昨天|昨日"), 1, GRANULARITY_DAY),
    (re.compile(r"上(?:个)?(?:周|星期)|最近一?周"), 7, GRANULARITY_DAY),
    (re.compile(r"上(?:个)?月"), 30, GRANULARITY_MONTH),
    (re.compile(r"去年"), 365, GRANULARITY_YEAR),
    (re.compile(r"最近|近期"), 7, GRANULARITY_DAY),
)
_AGO_EN = re.compile(
    r"\b(\d+)\s+(second|minute|hour|day|week|month|year)s?\s+ago\b", re.I
)
_AGO_ZH = re.compile(r"(\d+)\s*(秒|分钟|小时|天|周|星期|个月|月|年)前")
_UNIT_SECONDS = {
    "second": 1.0,
    "minute": 60.0,
    "hour": 3_600.0,
    "day": 86_400.0,
    "week": 7 * 86_400.0,
    "month": 30 * 86_400.0,
    "year": 365 * 86_400.0,
}
_UNIT_GRANULARITY = {
    "second": GRANULARITY_HOUR,
    "minute": GRANULARITY_HOUR,
    "hour": GRANULARITY_HOUR,
    "day": GRANULARITY_DAY,
    "week": GRANULARITY_DAY,
    "month": GRANULARITY_MONTH,
    "year": GRANULARITY_YEAR,
}
_ZH_UNIT = {
    "秒": "second",
    "分钟": "minute",
    "小时": "hour",
    "天": "day",
    "周": "week",
    "星期": "week",
    "个月": "month",
    "月": "month",
    "年": "year",
}


@dataclass(frozen=True)
class TemporalContext:
    """The time a query is asked about, and how strongly to weight it."""

    query_time: float
    granularity: int = GRANULARITY_DAY
    explicit: bool = False
    source: str = "now"
    matched: str = ""
    cleaned_text: str = ""

    @property
    def active(self) -> bool:
        return self.explicit


def _epoch(
    year: int,
    month: int = 1,
    day: int = 1,
    hour: int = 0,
    minute: int = 0,
) -> float | None:
    try:
        return datetime(year, month, day, hour, minute).timestamp()
    except ValueError:
        return None


_LEADING_CONNECTORS = re.compile(
    r"^(?:(?:as\s+of|as\s+at|prior\s+to|before|since|after|until|during|from|in|on)"
    r"\b|截至|截止|在|于|从|自|到|的)\s*",
    re.IGNORECASE,
)
_TRAILING_CONNECTORS = re.compile(
    r"\s+(?:as\s+of|as\s+at|prior\s+to|before|since|after|until|during|from|in|on)"
    r"\s*$",
    re.IGNORECASE,
)
_TRAILING_PARTICLES = re.compile(r"\s*(?:之前|以前|之后|以后|的)$")


def _strip_match(text: str, match: re.Match[str]) -> str:
    """Remove the temporal phrase and any connector it left behind."""

    cleaned = f"{text[: match.start()]} {text[match.end():]}"
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # Two passes handle stacked remnants such as "截至 的配置".
    for _ in range(2):
        cleaned = _LEADING_CONNECTORS.sub("", cleaned)
        cleaned = _TRAILING_CONNECTORS.sub("", cleaned)
        cleaned = _TRAILING_PARTICLES.sub("", cleaned)
    return cleaned.strip(" ,.;:，。；：")


def _resolve_absolute(text: str, now: float) -> tuple[float, int, str, str] | None:
    """Return ``(epoch, granularity, matched, cleaned)`` for an absolute date."""

    match = _ISO_DATE.search(text)
    if match:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
        hour = int(match.group(4) or 0)
        minute = int(match.group(5) or 0)
        value = _epoch(year, month, day, hour, minute)
        if value is not None:
            granularity = GRANULARITY_HOUR if match.group(4) else GRANULARITY_DAY
            return value, granularity, match.group(0), _strip_match(text, match)

    match = _CHINESE_DATE.search(text)
    if match:
        year = int(match.group(1))
        month = int(match.group(2) or 1)
        day = int(match.group(3) or 1)
        value = _epoch(year, month, day)
        if value is not None:
            if match.group(2) is None:
                granularity = GRANULARITY_YEAR
            elif match.group(3) is None:
                granularity = GRANULARITY_MONTH
            else:
                granularity = GRANULARITY_DAY
            return value, granularity, match.group(0), _strip_match(text, match)

    match = _SLASH_DATE.search(text)
    if match:
        value = _epoch(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if value is not None:
            return value, GRANULARITY_DAY, match.group(0), _strip_match(text, match)

    match = _ISO_MONTH.search(text)
    if match:
        value = _epoch(int(match.group(1)), int(match.group(2)))
        if value is not None:
            return value, GRANULARITY_MONTH, match.group(0), _strip_match(text, match)

    match = _ENGLISH_YEAR.search(text)
    if match:
        value = _epoch(int(match.group(1)))
        if value is not None:
            return value, GRANULARITY_YEAR, match.group(0), _strip_match(text, match)
    return None


def _resolve_relative(text: str, now: float) -> tuple[float, int, str, str] | None:
    for pattern, seconds, granularity in _RELATIVE_EN:
        match = pattern.search(text)
        if match:
            value = now - seconds * 86_400
            return value, granularity, match.group(0), _strip_match(text, match)
    for pattern, seconds, granularity in _RELATIVE_ZH:
        match = pattern.search(text)
        if match:
            value = now - seconds * 86_400
            return value, granularity, match.group(0), _strip_match(text, match)

    match = _AGO_EN.search(text)
    if match:
        amount = int(match.group(1))
        unit = match.group(2).lower()
        value = now - amount * _UNIT_SECONDS[unit]
        return (
            value,
            _UNIT_GRANULARITY[unit],
            match.group(0),
            _strip_match(text, match),
        )

    match = _AGO_ZH.search(text)
    if match:
        amount = int(match.group(1))
        unit = _ZH_UNIT[match.group(2)]
        value = now - amount * _UNIT_SECONDS[unit]
        return (
            value,
            _UNIT_GRANULARITY[unit],
            match.group(0),
            _strip_match(text, match),
        )
    return None


def parse_temporal_context(query: str, *, now: float | None = None) -> TemporalContext:
    """Extract the time a query asks about, if it names one."""

    moment = time.time() if now is None else float(now)
    text = str(query or "")
    resolved = _resolve_absolute(text, moment) or _resolve_relative(text, moment)
    if resolved is None:
        return TemporalContext(moment, GRANULARITY_DAY, False, "now", "", text)
    value, granularity, matched, cleaned = resolved
    return TemporalContext(
        query_time=value,
        granularity=granularity,
        explicit=True,
        source="query",
        matched=matched,
        cleaned_text=cleaned,
    )


def parse_time_value(value: str | float | int, *, now: float | None = None) -> tuple[float, int]:
    """Parse an explicit ``as_of`` value into ``(epoch, granularity)``.

    Raises ``ValueError`` when the value carries no usable time.
    """

    moment = time.time() if now is None else float(now)
    if isinstance(value, (int, float)):
        return float(value), GRANULARITY_DAY
    text = str(value or "").strip()
    if not text:
        raise ValueError("as_of must be a date, e.g. 2024-03-01")
    resolved = _resolve_absolute(text, moment) or _resolve_relative(text, moment)
    if resolved is None:
        raise ValueError(f"could not parse as_of value: {text!r}")
    epoch, granularity, _matched, _cleaned = resolved
    return epoch, granularity


def parse_as_of(
    value: str | float | int,
    *,
    now: float | None = None,
) -> TemporalContext:
    """Parse an explicit ``as_of`` value into an active context."""

    moment = time.time() if now is None else float(now)
    epoch, granularity = parse_time_value(value, now=moment)
    return TemporalContext(
        query_time=epoch,
        granularity=granularity,
        explicit=True,
        source="as_of",
        matched=str(value).strip(),
        cleaned_text="",
    )


def resolve_context(
    query: str,
    *,
    as_of: str | float | int | None = None,
    now: float | None = None,
) -> TemporalContext:
    """Combine a query's own time cue with an explicit ``as_of`` override."""

    context = parse_temporal_context(query, now=now)
    if as_of is None:
        return context
    moment = time.time() if now is None else float(now)
    epoch, granularity = parse_time_value(as_of, now=moment)
    return TemporalContext(
        query_time=epoch,
        granularity=granularity,
        explicit=True,
        source="as_of",
        matched=str(as_of),
        cleaned_text=context.cleaned_text or query,
    )


def temporal_compatibility(
    target: float,
    valid_from: float | None,
    valid_to: float | None,
    granularity: int = GRANULARITY_DAY,
) -> float:
    """How compatible a chunk's effective interval is with ``target``.

    ``1`` inside the interval, exponentially decaying outside it.  The decay
    unit follows the query granularity, so "as of 2024-03-01" punishes a
    one-year gap far more than a query that only names "2024".
    """

    if valid_from is None and valid_to is None:
        return NEUTRAL_TEMPORAL
    if valid_from is not None and target < valid_from:
        gap = valid_from - target
    elif valid_to is not None and target >= valid_to:
        gap = target - valid_to
    else:
        return 1.0
    scale = GRANULARITY_SECONDS.get(granularity, GRANULARITY_SECONDS[GRANULARITY_DAY])
    return math.exp(-max(0.0, gap) / scale)


def temporal_weight(context: TemporalContext) -> float:
    """TimelyRAG's query-adaptive ``alpha(Q)`` in ``[0, 1]``."""

    if not context.explicit:
        return 0.0
    raw = (
        _ALPHA_EXPLICIT
        + _ALPHA_GRANULARITY * (context.granularity / float(GRANULARITY_HOUR))
        + _ALPHA_BIAS
    )
    return 1.0 / (1.0 + math.exp(-raw))


def combine_scores(semantic: float, temporal: float, alpha: float) -> float:
    """``(1 - alpha) * S + alpha * T`` with a clamped weight."""

    weight = max(0.0, min(1.0, float(alpha)))
    return (1.0 - weight) * float(semantic) + weight * float(temporal)


def format_timestamp(value: float | None) -> str:
    if not value:
        return "?"
    return time.strftime("%Y-%m-%d", time.localtime(float(value)))


def format_interval(valid_from: float | None, valid_to: float | None) -> str:
    start = format_timestamp(valid_from)
    if valid_to is None:
        return f"{start}..open"
    return f"{start}..{format_timestamp(valid_to)}"


def describe_context(context: TemporalContext) -> str:
    if not context.explicit:
        return "temporal ranking off (no time cue)"
    label = GRANULARITY_LABELS.get(context.granularity, "day")
    return (
        f"as of {format_timestamp(context.query_time)} "
        f"({label} granularity, alpha={temporal_weight(context):.2f})"
    )
