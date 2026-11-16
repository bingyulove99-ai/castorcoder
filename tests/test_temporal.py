"""TimelyRAG-style temporal parsing, weighting and distance tests."""

from __future__ import annotations

from datetime import datetime

import pytest

from castorcoder.index.temporal import (
    GRANULARITY_DAY,
    GRANULARITY_HOUR,
    GRANULARITY_MONTH,
    GRANULARITY_YEAR,
    combine_scores,
    describe_context,
    format_interval,
    format_timestamp,
    parse_as_of,
    parse_temporal_context,
    parse_time_value,
    resolve_context,
    temporal_compatibility,
    temporal_weight,
)


def _ts(*args: int) -> float:
    return datetime(*args).timestamp()


def test_absolute_dates_and_granularity():
    day = parse_temporal_context("as of 2024-03-01")
    assert day.explicit and day.granularity == GRANULARITY_DAY
    assert day.query_time == _ts(2024, 3, 1)

    hour = parse_temporal_context("2024-03-01 14:30 error handling")
    assert hour.granularity == GRANULARITY_HOUR
    assert hour.query_time == _ts(2024, 3, 1, 14, 30)

    month = parse_temporal_context("改为 2024-03 版本的实现")
    assert month.granularity == GRANULARITY_MONTH
    assert month.query_time == _ts(2024, 3, 1)

    year = parse_temporal_context("what changed in 2023")
    assert year.granularity == GRANULARITY_YEAR
    assert year.query_time == _ts(2023, 1, 1)

    chinese = parse_temporal_context("截至2024年3月1日的配置")
    assert chinese.granularity == GRANULARITY_DAY
    assert chinese.query_time == _ts(2024, 3, 1)

    slash = parse_temporal_context("2024/03/01 policy")
    assert slash.granularity == GRANULARITY_DAY


def test_relative_phrases_use_the_supplied_now():
    now = _ts(2026, 6, 15)
    yesterday = parse_temporal_context("show yesterday's config", now=now)
    assert yesterday.explicit and yesterday.granularity == GRANULARITY_DAY
    assert yesterday.query_time == _ts(2026, 6, 14)

    chinese = parse_temporal_context("上周的权限校验", now=now)
    assert chinese.query_time == _ts(2026, 6, 8)
    assert chinese.granularity == GRANULARITY_DAY

    month = parse_temporal_context("last month retry policy", now=now)
    assert month.granularity == GRANULARITY_MONTH
    assert month.query_time == _ts(2026, 5, 16)

    ago = parse_temporal_context("config from 10 days ago", now=now)
    assert ago.query_time == _ts(2026, 6, 5)


def test_query_without_a_time_cue_is_inactive():
    context = parse_temporal_context("validate workspace path")
    assert not context.explicit
    assert temporal_weight(context) == 0.0
    assert context.cleaned_text == "validate workspace path"
    assert describe_context(context).startswith("temporal ranking off")


def test_temporal_phrase_is_removed_from_the_semantic_query():
    context = parse_temporal_context("as of 2024-03-01 maximum retry attempts")
    assert context.cleaned_text == "maximum retry attempts"

    chinese = parse_temporal_context("上周的权限校验")
    assert chinese.cleaned_text == "权限校验"

    year = parse_temporal_context("what changed in 2023")
    assert year.cleaned_text == "what changed"

    # Connector stripping must not eat the starts of real identifiers.
    identifier = parse_temporal_context("instrumentation limits as of 2024-03-01")
    assert identifier.cleaned_text == "instrumentation limits"


def test_temporal_weight_grows_with_finer_granularity():
    year = temporal_weight(parse_temporal_context("in 2023"))
    month = temporal_weight(parse_temporal_context("2023-06"))
    day = temporal_weight(parse_temporal_context("2023-06-01"))
    hour = temporal_weight(parse_temporal_context("2023-06-01 09:00"))
    assert 0 < year < month < day < hour <= 1.0


def test_compatibility_is_one_inside_and_decays_outside():
    start = _ts(2023, 1, 1)
    end = _ts(2024, 1, 1)
    inside = temporal_compatibility(_ts(2023, 6, 1), start, end, GRANULARITY_DAY)
    before = temporal_compatibility(_ts(2022, 1, 1), start, end, GRANULARITY_DAY)
    after = temporal_compatibility(_ts(2025, 1, 1), start, end, GRANULARITY_DAY)
    assert inside == 1.0
    assert 0.0 <= after < before < 1.0
    # A year-granularity query forgives the same gap far more than a day one.
    coarse = temporal_compatibility(_ts(2025, 1, 1), start, end, GRANULARITY_YEAR)
    assert coarse > after
    assert temporal_compatibility(0.0, None, None, GRANULARITY_DAY) == 0.5


def test_combine_scores_clamps_alpha():
    assert combine_scores(1.0, 0.0, 0.0) == 1.0
    assert combine_scores(1.0, 0.0, 1.0) == 0.0
    assert combine_scores(0.0, 1.0, 2.0) == 1.0
    assert combine_scores(1.0, 0.0, 0.25) == pytest.approx(0.75)


def test_resolve_context_prefers_explicit_as_of():
    context = resolve_context(
        "retry limit",
        as_of="2024-03-01",
        now=_ts(2026, 6, 15),
    )
    assert context.explicit and context.source == "as_of"
    assert context.query_time == _ts(2024, 3, 1)
    assert context.cleaned_text == "retry limit"

    from_query = resolve_context("retry limit as of 2024-03-01", as_of="2024-03-01")
    assert from_query.source == "as_of"


def test_parse_time_value_rejects_garbage():
    assert parse_time_value(1700000000)[0] == 1700000000.0
    with pytest.raises(ValueError):
        parse_time_value("not a date")
    with pytest.raises(ValueError):
        parse_time_value("")


def test_format_interval_and_describe_context():
    context = parse_temporal_context("2024-03-01")
    assert "2024-03-01" in format_interval(_ts(2024, 3, 1), None)
    assert format_interval(_ts(2024, 3, 1), _ts(2024, 6, 1)).startswith("2024-03-01..")
    assert "alpha=" in describe_context(context)


def test_invalid_absolute_dates_fall_through_or_deactivate():
    # 2024-02-31 is not a real day, and a malformed full date must not be
    # silently downgraded to a bare year.
    assert not parse_temporal_context("as of 2024-02-31").explicit
    assert parse_time_value("2024-02")[1] == GRANULARITY_MONTH

    # Slash dates have no month fallback, so a bad day disables the cue.
    assert not parse_temporal_context("2024/02/31").explicit
    assert not parse_temporal_context("").explicit


def test_chinese_month_and_year_variants():
    month = parse_temporal_context("2024年6月的配置")
    assert month.granularity == GRANULARITY_MONTH
    assert month.cleaned_text == "配置"

    year = parse_temporal_context("2024年的配置")
    assert year.granularity == GRANULARITY_YEAR


def test_relative_variants_and_ago_units():
    now = _ts(2026, 6, 15)
    hour = parse_temporal_context("3 hours ago", now=now)
    assert hour.granularity == GRANULARITY_HOUR
    assert hour.query_time == _ts(2026, 6, 15) - 3 * 3_600

    month = parse_temporal_context("2个月前", now=now)
    assert month.granularity == GRANULARITY_MONTH

    assert parse_temporal_context("last year", now=now).granularity == GRANULARITY_YEAR
    assert parse_temporal_context("recently", now=now).explicit
    assert parse_temporal_context("现在", now=now).explicit
    assert parse_temporal_context("去年", now=now).granularity == GRANULARITY_YEAR
    assert parse_temporal_context("今天", now=now).explicit
    assert parse_temporal_context("yesterday", now=now).explicit
    assert parse_temporal_context("last week", now=now).explicit


def test_parse_as_of_and_context_helpers():
    context = parse_as_of("2024-03-01")
    assert context.active and context.source == "as_of"

    query_context = resolve_context("retry policy as of 2024-03-01")
    assert query_context.source == "query"

    assert format_interval(None, None) == "?..open"
    assert format_timestamp(None) == "?"
    assert "hour granularity" in describe_context(
        parse_temporal_context("2024-03-01 10:00")
    )


def test_compatibility_handles_half_open_and_open_intervals():
    assert temporal_compatibility(0.0, None, 1.0, GRANULARITY_DAY) == 1.0
    assert temporal_compatibility(2.0, None, 1.0, GRANULARITY_DAY) < 1.0
    assert temporal_compatibility(0.0, 1.0, None, GRANULARITY_DAY) < 1.0
