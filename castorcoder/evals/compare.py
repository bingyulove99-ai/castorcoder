"""Noise-aware comparison of two evaluation reports.

Release gates should not treat a 2-point move on twenty trials as a
regression.  This module aligns per-attempt outcomes, uses a paired bootstrap
when the same instances were run under both versions, reports uncertainty and
effect size, and only marks a drop as blocking when it exceeds tolerance and
is statistically distinguishable from noise.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .statistics import (
    attempt_rows,
    cohens_d,
    paired_bootstrap,
    wilson_interval,
)


def load_report(path: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path, dict):
        return path
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _task_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(task.get("task_id")): task
        for task in report.get("tasks", [])
        if isinstance(task, dict) and task.get("task_id")
    }


def _score(task: dict[str, Any]) -> float:
    metrics = task.get("metrics") or {}
    value = metrics.get("pass_at_1", metrics.get("pass_rate"))
    if value is None:
        value = 1.0 if task.get("passed") else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _attempts(task: dict[str, Any]) -> int:
    metrics = task.get("metrics") or {}
    try:
        return max(1, int(metrics.get("attempts") or task.get("repeats") or 1))
    except (TypeError, ValueError):
        return 1


def _proportion_interval(task: dict[str, Any]) -> tuple[float, float]:
    metrics = task.get("metrics") or {}
    attempts = _attempts(task)
    passes = metrics.get("passes")
    if passes is None:
        passes = round(_score(task) * attempts)
    return wilson_interval(int(passes), attempts)


def _aligned_attempts(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> tuple[list[float], list[float]]:
    base_rows = {
        (row["id"], row["attempt"]): float(row["passed"])
        for row in attempt_rows(baseline)
    }
    cand_rows = {
        (row["id"], row["attempt"]): float(row["passed"])
        for row in attempt_rows(candidate)
    }
    common = sorted(set(base_rows) & set(cand_rows))
    return (
        [base_rows[key] for key in common],
        [cand_rows[key] for key in common],
    )


def compare_reports(
    baseline: str | Path | dict[str, Any],
    candidate: str | Path | dict[str, Any],
    *,
    tolerance: float = 0.02,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    base = load_report(baseline)
    cand = load_report(candidate)
    base_tasks = _task_map(base)
    cand_tasks = _task_map(cand)
    rows: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    missing: list[str] = []

    for task_id, candidate_task in sorted(cand_tasks.items()):
        if candidate_task.get("skipped"):
            continue
        baseline_task = base_tasks.get(task_id)
        if baseline_task is None or baseline_task.get("skipped"):
            missing.append(task_id)
            continue
        base_score = _score(baseline_task)
        cand_score = _score(candidate_task)
        delta = cand_score - base_score
        base_values, cand_values = _aligned_attempts(baseline_task, candidate_task)
        if len(base_values) >= 2:
            test = paired_bootstrap(
                base_values,
                cand_values,
                confidence=confidence,
                seed=seed,
            )
            significant = bool(test["significant"])
            ci = test["ci95"]
            p_value = test["p_value"]
            comparable = True
        else:
            base_low, base_high = _proportion_interval(baseline_task)
            cand_low, cand_high = _proportion_interval(candidate_task)
            significant = base_high < cand_low or cand_high < base_low
            ci = [delta, delta]
            p_value = None
            comparable = False
        regressed = delta < -abs(tolerance) and (significant or not comparable)
        improved = delta > abs(tolerance) and (significant or not comparable)
        row = {
            "task_id": task_id,
            "kind": candidate_task.get("kind"),
            "severity": candidate_task.get("severity", "normal"),
            "baseline": base_score,
            "candidate": cand_score,
            "delta": delta,
            "ci95": ci,
            "p_value": p_value,
            "significant": significant,
            "comparable": comparable,
            "aligned_attempts": len(base_values),
            "effect_size": cohens_d(base_values, cand_values)
            if base_values and cand_values
            else 0.0,
            "regressed": regressed,
            "improved": improved,
            "tags": candidate_task.get("tags") or [],
        }
        rows.append(row)
        if regressed:
            regressions.append(row)
        elif improved:
            improvements.append(row)

    common_ids = [key for key in cand_tasks if key in base_tasks]
    total_base = sum(
        _score(base_tasks[key]) * _attempts(cand_tasks[key]) for key in common_ids
    )
    total_cand = sum(_score(cand_tasks[key]) * _attempts(cand_tasks[key]) for key in common_ids)
    total_weight = sum(_attempts(cand_tasks[key]) for key in common_ids)
    baseline_pass = total_base / total_weight if total_weight else 0.0
    candidate_pass = total_cand / total_weight if total_weight else 0.0
    blocking = [
        row
        for row in regressions
        if row["severity"] in {"critical", "high"} or "safety" in row["tags"]
    ]
    manifest_warnings = _manifest_warnings(base.get("manifest"), cand.get("manifest"))
    return {
        "baseline": base.get("suite", ""),
        "candidate": cand.get("suite", ""),
        "tolerance": tolerance,
        "confidence": confidence,
        "baseline_pass_at_1": baseline_pass,
        "candidate_pass_at_1": candidate_pass,
        "delta": candidate_pass - baseline_pass,
        "tasks": rows,
        "regressions": regressions,
        "improvements": improvements,
        "blocking_regressions": blocking,
        "missing_in_baseline": missing,
        "manifest_warnings": manifest_warnings,
        "passed": not blocking and not missing,
    }


def _manifest_warnings(
    base: dict[str, Any] | None, cand: dict[str, Any] | None
) -> list[str]:
    if not base or not cand:
        return ["one or both reports have no manifest; reproducibility cannot be verified"]
    warnings: list[str] = []
    if base.get("suite", {}).get("sha256") != cand.get("suite", {}).get("sha256"):
        warnings.append("suite file changed between baseline and candidate")
    if base.get("harness_sha256") != cand.get("harness_sha256"):
        warnings.append("harness source changed between baseline and candidate")
    base_model = base.get("model", {}).get("model")
    cand_model = cand.get("model", {}).get("model")
    if base_model != cand_model:
        warnings.append(f"model changed from {base_model!r} to {cand_model!r}")
    base_datasets = base.get("datasets", {})
    cand_datasets = cand.get("datasets", {})
    for name, info in cand_datasets.items():
        if name not in base_datasets:
            warnings.append(f"dataset {name!r} is new in the candidate")
        elif info.get("sha256") != base_datasets[name].get("sha256"):
            warnings.append(f"dataset {name!r} changed between baseline and candidate")
    return warnings


def render_comparison(comparison: dict[str, Any]) -> str:
    lines = [
        f"baseline={comparison['baseline']} candidate={comparison['candidate']}",
        f"pass@1 {comparison['baseline_pass_at_1']:.1%} -> "
        f"{comparison['candidate_pass_at_1']:.1%} "
        f"({comparison['delta']:+.1%})",
        f"regressions={len(comparison['regressions'])} "
        f"blocking={len(comparison['blocking_regressions'])} "
        f"improvements={len(comparison['improvements'])}",
    ]
    for warning in comparison.get("manifest_warnings", []):
        lines.append(f"warning: {warning}")
    for row in comparison["regressions"]:
        mark = "BLOCK" if row in comparison["blocking_regressions"] else "warn"
        lines.append(
            f"[{mark}] {row['task_id']}: {row['baseline']:.1%} -> "
            f"{row['candidate']:.1%} ({row['delta']:+.1%}, "
            f"significant={row['significant']})"
        )
    return "\n".join(lines)
