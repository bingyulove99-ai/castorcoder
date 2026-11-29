"""Small-sample statistics for agent evaluation.

Agent benchmarks report proportions estimated from a handful of trials, so a
bare percentage is not enough: the same 8/10 result is compatible with very
different true success rates.  This module keeps the harness dependency-free
while providing the estimates a production scorecard needs:

* unbiased ``pass@k`` (at least one success in ``k`` trials) and ``pass^k``
  (all ``k`` trials succeed, the reliability metric popularised by tau-bench);
* Wilson intervals for binomial rates;
* bootstrap confidence intervals for means and paired differences;
* effect sizes and a permutation test for release-to-release comparisons;
* flake rate: tasks whose independent trials disagree with each other.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

DEFAULT_K = (1, 3, 5)


def pass_at_k(attempts: int, passes: int, k: int) -> float:
    """Unbiased estimator of the chance that at least one of ``k`` trials passes.

    Uses the combinatorial form from the Codex paper instead of ``1 - p**k`` so
    small samples are not biased.  Returns 0.0 when the sample cannot support
    ``k`` trials.
    """

    n = max(0, int(attempts))
    c = max(0, min(int(passes), n))
    k = max(1, int(k))
    if n <= 0 or k > n:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_power_k(attempts: int, passes: int, k: int) -> float:
    """Unbiased estimator that **all** ``k`` trials pass (reliability)."""

    n = max(0, int(attempts))
    c = max(0, min(int(passes), n))
    k = max(1, int(k))
    if n <= 0 or k > n or c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def flake_rate(groups: Iterable[Iterable[bool]]) -> float:
    """Fraction of tasks whose repeated attempts disagree.

    ``groups`` is one iterable of booleans per task (or per dataset instance).
    A task that passes twice and fails once is flaky; one that fails every time
    is consistently broken, not flaky.
    """

    total = 0
    mixed = 0
    for outcomes in groups:
        values = [bool(value) for value in outcomes]
        if len(values) < 2:
            continue
        total += 1
        if any(values) and not all(values):
            mixed += 1
    return mixed / total if total else 0.0


def reliability(
    rows: Sequence[dict[str, Any]],
    *,
    k_values: Sequence[int] = DEFAULT_K,
    group_key: str = "task_id",
) -> dict[str, Any]:
    """Summarise repeated trials into pass@1, pass@k and pass^k.

    ``rows`` must carry ``passed`` plus an optional grouping key.  The result is
    deliberately explicit about sample size because a pass@5 computed from
    three trials is not a measurement.
    """

    outcomes = [bool(row.get("passed")) for row in rows]
    attempts = len(outcomes)
    passes = sum(outcomes)
    groups: dict[str, list[bool]] = defaultdict(list)
    for position, row in enumerate(rows):
        groups[str(row.get(group_key) or position)].append(bool(row.get("passed")))
    result: dict[str, Any] = {
        "attempts": attempts,
        "passes": passes,
        "pass_at_1": (passes / attempts) if attempts else 0.0,
        "pass_at_1_ci95": list(wilson_interval(passes, attempts)),
        "flake_rate": flake_rate(groups.values()),
        "instances": len(groups),
    }
    for k in k_values:
        key = int(k)
        if key == 1:
            # pass@1 is the attempt-level rate, already computed above.  It is
            # not an average of per-instance rates (which would weight a
            # single-attempt instance as much as a ten-attempt one).
            result["pass_power_1"] = result["pass_at_1"]
            continue
        eligible = [
            values for values in groups.values() if len(values) >= key
        ]
        if eligible:
            # Average per instance: a pass@3 over one dataset instance must not
            # be diluted by hundreds of single-attempt instances.
            result[f"pass_at_{key}"] = sum(
                pass_at_k(len(values), sum(values), key) for values in eligible
            ) / len(eligible)
            result[f"pass_power_{key}"] = sum(
                pass_power_k(len(values), sum(values), key) for values in eligible
            ) / len(eligible)
        else:
            result[f"pass_at_{key}"] = None
            result[f"pass_power_{key}"] = None
    return result


def wilson_interval(successes: int, attempts: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""

    if attempts <= 0:
        return (0.0, 0.0)
    successes = max(0, min(successes, attempts))
    p = successes / attempts
    denominator = 1.0 + z * z / attempts
    centre = (p + z * z / (2 * attempts)) / denominator
    half = (
        z
        * math.sqrt(p * (1.0 - p) / attempts + z * z / (4.0 * attempts * attempts))
        / denominator
    )
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: Sequence[float], fraction: float) -> float:
    """Linear-interpolation percentile (0 <= fraction <= 1)."""

    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    centre = mean(values)
    return math.sqrt(sum((value - centre) ** 2 for value in values) / len(values))


def bootstrap_ci(
    values: Sequence[float],
    *,
    statistic: Callable[[Sequence[float]], float] = mean,
    confidence: float = 0.95,
    iterations: int = 2_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a statistic of one sample."""

    sample = [float(value) for value in values]
    if not sample:
        return (0.0, 0.0)
    if len(sample) == 1:
        return (sample[0], sample[0])
    rng = random.Random(seed)
    estimates = [
        statistic([sample[rng.randrange(len(sample))] for _ in sample])
        for _ in range(max(100, iterations))
    ]
    tail = (1.0 - max(0.0, min(1.0, confidence))) / 2.0
    return (percentile(estimates, tail), percentile(estimates, 1.0 - tail))


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    confidence: float = 0.95,
    iterations: int = 4_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap for ``candidate - baseline`` on aligned observations.

    Pairing matters: the same benchmark instances are run under both versions,
    so resampling instances (not raw rows) removes between-instance difficulty
    from the comparison.
    """

    if len(baseline) != len(candidate) or not baseline:
        return {
            "delta": 0.0,
            "ci95": [0.0, 0.0],
            "p_value": 1.0,
            "iterations": 0,
            "significant": False,
        }
    differences = [float(b) - float(a) for a, b in zip(baseline, candidate, strict=False)]
    observed = mean(differences)
    rng = random.Random(seed)
    estimates = [
        mean([differences[rng.randrange(len(differences))] for _ in differences])
        for _ in range(max(200, iterations))
    ]
    tail = (1.0 - max(0.0, min(1.0, confidence))) / 2.0
    low = percentile(estimates, tail)
    high = percentile(estimates, 1.0 - tail)
    # Two-sided bootstrap sign test: how often the resampled mean crosses zero.
    crossing = sum(1 for value in estimates if value <= 0)
    p_value = min(1.0, 2.0 * min(crossing, len(estimates) - crossing) / len(estimates))
    return {
        "delta": observed,
        "ci95": [low, high],
        "p_value": p_value,
        "iterations": len(estimates),
        "significant": (low > 0.0 or high < 0.0),
    }


def cohens_d(baseline: Sequence[float], candidate: Sequence[float]) -> float:
    """Standardised mean difference (candidate - baseline)."""

    if not baseline or not candidate:
        return 0.0
    pooled = math.sqrt(
        (std(baseline) ** 2 + std(candidate) ** 2) / 2.0
    )
    if pooled == 0.0:
        return 0.0
    return (mean(candidate) - mean(baseline)) / pooled


def cohen_kappa(human: Sequence[Any], judge: Sequence[Any]) -> float:
    """Chance-corrected agreement between two binary labellers."""

    if len(human) != len(judge) or not human:
        return 0.0
    labels = sorted({str(value) for value in [*human, *judge]})
    if len(labels) < 2:
        return 1.0 if list(map(str, human)) == list(map(str, judge)) else 0.0
    observed = sum(1 for a, b in zip(human, judge, strict=False) if str(a) == str(b)) / len(human)
    expected = 0.0
    for label in labels:
        expected += (
            sum(1 for value in human if str(value) == label) / len(human)
            * sum(1 for value in judge if str(value) == label) / len(judge)
        )
    if expected >= 1.0:
        return 0.0
    return (observed - expected) / (1.0 - expected)


def attempt_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract aligned per-attempt rows from a report task entry.

    Generation benchmarks store ``metrics.results``; live/scripted tasks store
    ``metrics.attempts_detail``.  Returning a stable shape lets the comparison
    layer work across all kinds without special cases at the call site.
    """

    metrics = result.get("metrics") or {}
    rows = metrics.get("results") or metrics.get("attempts_detail") or []
    if not isinstance(rows, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        cleaned.append(
            {
                "id": str(row.get("id") or row.get("instance_id") or position),
                "attempt": int(row.get("attempt") or 0),
                "passed": bool(row.get("passed")),
                "task_id": str(result.get("task_id") or ""),
            }
        )
    return cleaned
