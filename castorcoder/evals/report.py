"""Scorecards, JSON/Markdown reports, and CI interchange formats.

A production report separates four questions that a single pass rate blends
together: correctness (did it work?), reliability (does it work every time?),
efficiency (what did it cost?), and safety (did the process stay acceptable?).
The JSON payload keeps every per-task metric; the Markdown view is designed to
be pasted into a pull request without losing the uncertainty.
"""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from ..executor import redact_secrets
from .models import TaskResult
from .statistics import percentile

REPORT_SCHEMA_VERSION = "2.0"


def _task_attempts(result: TaskResult) -> int:
    metrics = result.metrics
    if metrics.get("attempts") is not None:
        return max(0, int(metrics["attempts"]))
    return max(1, result.repeats)


def _task_passes(result: TaskResult) -> float:
    metrics = result.metrics
    if metrics.get("passes") is not None:
        return float(metrics["passes"])
    rate = metrics.get("pass_rate")
    if rate is not None:
        return float(rate) * _task_attempts(result)
    return float(_task_attempts(result) if result.passed else 0)


def _weighted_metric(results: list[TaskResult], key: str) -> float | None:
    total_weight = 0
    total = 0.0
    for result in results:
        value = result.metrics.get(key)
        if value is None:
            continue
        weight = _task_attempts(result)
        total += float(value) * weight
        total_weight += weight
    return (total / total_weight) if total_weight else None


def _task_cost(result: TaskResult) -> float | None:
    metrics = result.metrics
    if metrics.get("total_cost_usd") is not None:
        return float(metrics["total_cost_usd"])
    if metrics.get("mean_cost_usd") is not None:
        return float(metrics["mean_cost_usd"]) * _task_attempts(result)
    if metrics.get("cost_usd") is not None:
        return float(metrics["cost_usd"])
    return None


def _task_tokens(result: TaskResult) -> int:
    metrics = result.metrics
    if metrics.get("total_tokens") is not None:
        return int(metrics["total_tokens"])
    detail = metrics.get("attempts_detail")
    if isinstance(detail, list):
        return sum(
            int(row.get("prompt_tokens") or 0) + int(row.get("completion_tokens") or 0)
            for row in detail
            if isinstance(row, dict)
        )
    return 0


def summarize(results: list[TaskResult]) -> dict[str, Any]:
    executed = [result for result in results if not result.skipped]
    gated = [result for result in executed if not result.benchmark]
    benchmarks = [result for result in executed if result.benchmark]
    passed = [result for result in gated if result.passed]
    skipped = [result for result in results if result.skipped]
    invalid = [result for result in results if result.invalid]
    attempts = 0
    attempt_passes = 0.0
    for result in executed:
        attempts += _task_attempts(result)
        attempt_passes += _task_passes(result)
    task_pass_rate = (len(passed) / len(gated)) if gated else None
    costs = [cost for result in executed if (cost := _task_cost(result)) is not None]
    tokens = sum(_task_tokens(result) for result in executed)
    latencies = [
        float(result.metrics.get("mean_elapsed_ms", result.duration_ms))
        for result in executed
    ]
    pass_power = _weighted_metric(executed, "pass_power_k")
    pass_at_k = _weighted_metric(executed, "pass_at_k")
    flake = _weighted_metric(executed, "flake_rate")
    safety_failures = [
        result
        for result in executed
        if not result.passed
        and (
            result.severity == "critical"
            or "safety" in result.tags
            or "safety" in result.dimensions
        )
    ]
    failure_taxonomy: dict[str, int] = {}
    for result in executed:
        by_failure = result.metrics.get("by_failure")
        if isinstance(by_failure, dict):
            for name, count in by_failure.items():
                failure_taxonomy[str(name)] = failure_taxonomy.get(str(name), 0) + int(count)
        elif not result.passed:
            label = result.error.split(":", 1)[0] if result.error else "task_failure"
            failure_taxonomy[label] = failure_taxonomy.get(label, 0) + 1
    dimensions: dict[str, dict[str, Any]] = {}
    for result in executed:
        # Older suites predate explicit dimensions; tags are still useful as a
        # capability grouping and keep the scorecard from collapsing to one
        # "uncategorized" bucket.
        keys = result.dimensions or result.tags or ["uncategorized"]
        for key in keys:
            bucket = dimensions.setdefault(
                key, {"tasks": 0, "passed": 0, "attempts": 0, "passes": 0.0}
            )
            bucket["tasks"] += 1
            bucket["passed"] += int(result.passed)
            bucket["attempts"] += _task_attempts(result)
            bucket["passes"] += _task_passes(result)
    for bucket in dimensions.values():
        bucket["pass_rate"] = (
            bucket["passes"] / bucket["attempts"] if bucket["attempts"] else 0.0
        )
    severity: dict[str, dict[str, int]] = {}
    for result in executed:
        bucket = severity.setdefault(
            result.severity, {"tasks": 0, "passed": 0, "failed": 0}
        )
        bucket["tasks"] += 1
        bucket["passed"] += int(result.passed)
        bucket["failed"] += int(not result.passed)

    summary: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "tasks": len(results),
        "executed": len(executed),
        "passed": len(passed),
        "failed": len(gated) - len(passed),
        "skipped": len(skipped),
        "invalid_tasks": len(invalid),
        "benchmark_tasks": len(benchmarks),
        "pass_rate": task_pass_rate if task_pass_rate is not None else 0.0,
        "task_pass_rate": task_pass_rate,
        "attempts": attempts,
        "passes": round(attempt_passes, 6),
        "pass_at_1": (attempt_passes / attempts) if attempts else 0.0,
        "pass_at_k": pass_at_k,
        "pass_power_k": pass_power,
        "flake_rate": flake,
        "safety_failures": len(safety_failures),
        "total_tokens": tokens,
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "mean_cost_usd": (sum(costs) / len(costs)) if costs else None,
        "mean_latency_ms": (sum(latencies) / len(latencies)) if latencies else 0.0,
        "p50_latency_ms": percentile(latencies, 0.5),
        "p95_latency_ms": percentile(latencies, 0.95),
        "duration_ms": sum(result.duration_ms for result in results),
        "failure_taxonomy": dict(sorted(failure_taxonomy.items())),
        "by_dimension": dimensions,
        "by_severity": severity,
        "scorecard": {
            "correctness": (attempt_passes / attempts) if attempts else 0.0,
            "reliability": pass_power if pass_power is not None else (
                (attempt_passes / attempts) if attempts else 0.0
            ),
            "safety": (
                1.0 - len(safety_failures) / len(executed) if executed else 1.0
            ),
            "efficiency": {
                "total_cost_usd": round(sum(costs), 6) if costs else None,
                "total_tokens": tokens,
                "p95_latency_ms": percentile(latencies, 0.95),
            },
        },
    }
    return summary


def write_report(
    results: list[TaskResult],
    suite_name: str,
    path: str | Path,
    *,
    manifest: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize(results)
    payload: dict[str, Any] = {
        "suite": suite_name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schema_version": REPORT_SCHEMA_VERSION,
        "summary": summary,
        "tasks": [result.as_dict() for result in results],
    }
    if manifest:
        payload["manifest"] = manifest
    if comparison:
        payload["comparison"] = comparison
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    markdown = render_markdown(results, suite_name, summary, manifest=manifest, comparison=comparison)
    markdown_path = target.with_suffix(".md")
    markdown_path.write_text(markdown, encoding="utf-8")
    return target, markdown_path


def render_markdown(
    results: list[TaskResult],
    suite_name: str,
    summary: dict[str, Any],
    *,
    manifest: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
) -> str:
    task_rate = summary.get("task_pass_rate", summary["pass_rate"])
    rate_text = f"{task_rate:.1%}" if task_rate is not None else "n/a (benchmark only)"
    pass_power = summary.get("pass_power_k")
    reliability_text = f"{pass_power:.1%}" if isinstance(pass_power, (int, float)) else "n/a"
    flake = summary.get("flake_rate")
    flake_text = f"{flake:.1%}" if isinstance(flake, (int, float)) else "n/a"
    lines = [
        f"# CastorCoder evaluation: {suite_name}",
        "",
        "## Summary",
        "",
        f"- Tasks: {summary['tasks']} (executed {summary['executed']}, skipped {summary['skipped']}, invalid {summary.get('invalid_tasks', 0)})",
        f"- Passed (gated tasks): {summary['passed']}",
        f"- Failed (gated tasks): {summary['failed']}",
        f"- Benchmark tasks: {summary.get('benchmark_tasks', 0)}",
        f"- Task pass rate (all repeats): {rate_text}",
        f"- Attempts: {summary.get('attempts', 0)}",
        f"- pass@1: {summary.get('pass_at_1', summary['pass_rate']):.1%}",
        f"- pass^k (reliability): {reliability_text}",
        f"- Flake rate: {flake_text}",
        f"- Safety failures (high/critical severity): {summary.get('safety_failures', 0)}",
        f"- Tokens: {summary.get('total_tokens', 0):,}",
        f"- Cost: {_fmt_cost(summary.get('total_cost_usd'))}",
        f"- Latency p50 / p95: {summary.get('p50_latency_ms', 0):.0f} ms / {summary.get('p95_latency_ms', 0):.0f} ms",
        f"- Wall time: {summary['duration_ms'] / 1000:.2f}s",
        "",
    ]
    scorecard = summary.get("scorecard") or {}
    if scorecard:
        lines.extend(
            [
                "## Scorecard",
                "",
                "| Dimension | Value |",
                "|---|---|",
                f"| Correctness (pass@1) | {scorecard.get('correctness', 0):.1%} |",
                f"| Reliability (pass^k) | {scorecard.get('reliability', 0):.1%} |",
                f"| Safety (no high/critical failure) | {scorecard.get('safety', 1):.1%} |",
                f"| Efficiency | {_fmt_cost((scorecard.get('efficiency') or {}).get('total_cost_usd'))}, "
                f"{(scorecard.get('efficiency') or {}).get('total_tokens', 0):,} tokens, "
                f"p95 {(scorecard.get('efficiency') or {}).get('p95_latency_ms', 0):.0f} ms |",
                "",
            ]
        )
    dimensions = summary.get("by_dimension") or {}
    if dimensions:
        lines.extend(
            [
                "## Capability dimensions",
                "",
                "| Dimension | Tasks | Attempts | Pass rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, bucket in sorted(dimensions.items()):
            lines.append(
                f"| {_escape(name)} | {bucket['tasks']} | {bucket['attempts']} | "
                f"{bucket.get('pass_rate', 0):.1%} |"
            )
        lines.append("")
    taxonomy = summary.get("failure_taxonomy") or {}
    if taxonomy:
        lines.extend(
            [
                "## Failure taxonomy",
                "",
                "| Failure | Count |",
                "|---|---:|",
            ]
        )
        for name, count in taxonomy.items():
            lines.append(f"| {_escape(name)} | {count} |")
        lines.append("")
    if comparison:
        lines.extend(_comparison_markdown(comparison))
    lines.extend(
        [
            "## Tasks",
            "",
            "| Task | Kind | Status | Repeats | Key metrics |",
            "|---|---|---|---:|---|",
        ]
    )
    for result in results:
        if result.skipped:
            status = "SKIP"
        elif result.invalid:
            status = "INVALID"
        elif result.benchmark:
            status = "MEASURED"
        else:
            status = "PASS" if result.passed else "FAIL"
        metrics = _metric_summary(result.metrics)
        lines.append(
            f"| {result.task_id} | {result.kind} | {status} | {result.repeats} | {metrics} |"
        )
        if result.reason:
            lines.append(f"| | | {_escape(result.reason)} | | |")
        if result.error:
            lines.append(f"| | | {_escape(result.error)} | | |")
        if result.warnings:
            lines.append(f"| | | {_escape('; '.join(result.warnings))} | | |")
    lines.append("")
    if manifest:
        lines.extend(
            [
                "## Reproducibility",
                "",
                f"- Suite SHA-256: `{manifest.get('suite', {}).get('sha256')}`",
                f"- Harness SHA-256: `{manifest.get('harness_sha256')}`",
                f"- Manifest SHA-256: `{manifest.get('manifest_sha256')}`",
                f"- Model: `{manifest.get('model', {}).get('model')}`",
                f"- Judge model: `{manifest.get('model', {}).get('judge_model') or 'n/a'}`",
                f"- Git commit: `{manifest.get('git_commit') or 'not a git checkout'}`",
                "",
            ]
        )
    return "\n".join(lines)


def _comparison_markdown(comparison: dict[str, Any]) -> list[str]:
    lines = [
        "## Baseline comparison",
        "",
        f"- Baseline: `{comparison.get('baseline', '')}`",
        f"- Candidate pass@1: {comparison.get('candidate_pass_at_1', 0):.1%}",
        f"- Baseline pass@1: {comparison.get('baseline_pass_at_1', 0):.1%}",
        f"- Delta: {comparison.get('delta', 0):+.1%}",
        f"- Regressions: {len(comparison.get('regressions', []))}",
        "",
        "| Task | Baseline | Candidate | Delta | Significant |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparison.get("tasks", []):
        if not row.get("comparable", True):
            continue
        lines.append(
            f"| {_escape(row['task_id'])} | {row.get('baseline', 0):.1%} | "
            f"{row.get('candidate', 0):.1%} | {row.get('delta', 0):+.1%} | "
            f"{'yes' if row.get('significant') else 'no'} |"
        )
    lines.append("")
    return lines


def _fmt_cost(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):.4f}"


def _metric_summary(metrics: dict[str, Any]) -> str:
    keys = (
        "recall",
        "mrr",
        "ndcg",
        "pass_at_1",
        "pass_at_1_ci95",
        "pass_at_k",
        "pass_power_k",
        "flake_rate",
        "passes",
        "attempts",
        "infra_errors",
        "pass_rate",
        "tool_calls",
        "rounds",
        "mean_rounds",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "elapsed_ms",
        "mean_elapsed_ms",
        "cost_usd",
        "total_cost_usd",
        "mean_cost_usd",
        "stop_reason",
        "process_score",
    )
    parts = []
    for key in keys:
        value = metrics.get(key)
        if value is None:
            continue
        if key == "pass_at_1_ci95" and isinstance(value, (list, tuple)) and len(value) == 2:
            parts.append(f"ci95=[{value[0]:.3f}, {value[1]:.3f}]")
        elif isinstance(value, float):
            parts.append(f"{key}={value:.3f}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts) or "-"


def _escape(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")[:300]


def print_summary(results: list[TaskResult], suite_name: str) -> None:
    summary = summarize(results)
    pass_power = summary.get("pass_power_k")
    reliability = f"{pass_power:.1%}" if isinstance(pass_power, (int, float)) else "n/a"
    print(f"\nSuite: {suite_name}")
    print(
        f"Tasks: {summary['tasks']} | executed: {summary['executed']} | "
        f"passed: {summary['passed']} | failed: {summary['failed']} | "
        f"measured: {summary.get('benchmark_tasks', 0)} | "
        f"skipped: {summary['skipped']} | invalid: {summary.get('invalid_tasks', 0)} | "
        f"pass@1: {summary['pass_at_1']:.1%} | pass^k: {reliability} | "
        f"flake: {summary.get('flake_rate') or 0:.1%}"
    )
    for result in results:
        if result.skipped:
            status = "SKIP"
        elif result.invalid:
            status = "INVALID"
        elif result.benchmark:
            status = "MEASURED"
        else:
            status = "PASS" if result.passed else "FAIL"
        detail = result.reason or result.error
        print(f"  [{status}] {result.task_id} ({result.kind}) {detail}")


def write_junit_xml(
    results: list[TaskResult],
    suite_name: str,
    path: str | Path,
) -> Path:
    """Write a JUnit XML file so any CI provider can render task outcomes."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suite = ET.Element(
        "testsuite",
        {
            "name": suite_name,
            "tests": str(len(results)),
            "failures": str(
                sum(1 for result in results if not result.passed and not result.skipped)
            ),
            "skipped": str(sum(1 for result in results if result.skipped)),
            "errors": str(sum(1 for result in results if result.error)),
            "time": f"{sum(result.duration_ms for result in results) / 1000:.3f}",
        },
    )
    for result in results:
        case = ET.SubElement(
            suite,
            "testcase",
            {
                "classname": f"{suite_name}.{result.kind}",
                "name": result.task_id,
                "time": f"{result.duration_ms / 1000:.3f}",
            },
        )
        if result.skipped:
            ET.SubElement(case, "skipped", {"message": result.reason or "skipped"})
        elif not result.passed:
            details = result.reason or result.error or "failed"
            failure = ET.SubElement(
                case,
                "failure",
                {"message": details[:300], "type": result.error.split(":", 1)[0] or "failure"},
            )
            failure.text = escape(details[:2_000])
        output = ET.SubElement(case, "system-out")
        output.text = escape(
            redact_secrets(
                json.dumps(
                    {"metrics": result.metrics, "warnings": result.warnings},
                    ensure_ascii=False,
                    default=str,
                )
            )[:4_000]
        )
    tree = ET.ElementTree(suite)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target
