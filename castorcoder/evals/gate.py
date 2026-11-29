"""Production release gate for CastorCoder.

The gate is deliberately layered.  Unit tests catch code defects; the offline
suite catches runtime regressions without a network; the quality suite adds
trajectory, safety and reliability contracts; the optional live tier compares a
real-model benchmark against a recorded baseline.  Safety failures and invalid
benchmark tasks are blocking regardless of the aggregate score.

Exit code 0 means GATE OPEN, 1 means GATE CLOSED.
"""

from __future__ import annotations

import contextlib
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .compare import compare_reports
from .models import load_suite
from .report import summarize
from .runner import EvalOptions, run_suite


def _remove_tree(path: Path, attempts: int = 5) -> None:
    """Best-effort removal of a scratch tree.

    SQLite connections on Windows can outlive the evaluation loop by a few
    milliseconds, so a single ``rmtree`` occasionally fails and leaves the
    gate's work directory behind.  Retry briefly after forcing a GC; anything
    still locked stays under the ignored ``.tmp`` tree rather than in the
    repository root.
    """

    for attempt in range(attempts):
        gc.collect()
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == attempts - 1:
                return
            time.sleep(0.2)


@dataclass
class GateVerdict:
    timestamp: str
    tier1_unit_tests: bool
    tier2_regression_suite: bool
    tier1_details: dict[str, Any]
    tier2_details: dict[str, Any]
    passed: bool
    reason: str = ""
    schema_version: str = "2.0"
    tier3_quality_suite: bool = True
    tier3_details: dict[str, Any] = field(default_factory=dict)
    tier4_live_benchmark: bool = False
    tier4_details: dict[str, Any] = field(default_factory=dict)
    scorecard: dict[str, Any] = field(default_factory=dict)
    blockers: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    comparison: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


class ReleaseGate:
    """Orchestrates multi-tier test suites and enforces release invariants."""

    def __init__(self, repo_root: Path | str | None = None) -> None:
        self.root = Path(repo_root or Path(__file__).resolve().parents[2])

    def run_unit_tests(self, test_path: str = "tests") -> tuple[bool, dict[str, Any]]:
        """Run pytest unit test suite and return (passed, counts)."""

        cmd = [sys.executable, "-m", "pytest", "-q", str(self.root / test_path)]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                check=False,
            )
            passed = proc.returncode == 0
            return passed, {"exit_code": proc.returncode}
        except Exception as exc:
            return False, {"error": str(exc), "exit_code": -1}

    def run_suite_path(
        self, suite_path: str, *, work_name: str = "suite", verbose: bool = False
    ) -> tuple[bool, dict[str, Any], list[Any]]:
        """Run one suite and return (passed, details, results)."""

        path = self.root / suite_path
        if not path.is_file():
            return False, {"error": f"suite file not found: {suite_path}"}, []
        suite = load_suite(path)

        # Keep gate scratch space inside the ignored ``.tmp`` tree and remove it
        # afterwards.  ``tempfile.gettempdir()`` can resolve to the project
        # directory on Windows when the system temp directory is restricted,
        # which previously left multi-megabyte ``castorcoder_gate_*`` folders
        # behind in the repository root.
        scratch = self.root / ".tmp" / "gate"
        scratch.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=f"{work_name}-", dir=scratch))
        try:
            results = run_suite(
                suite, EvalOptions(work_root=work_dir, verbose=verbose)
            )
        finally:
            _remove_tree(work_dir)
        summary = summarize(results)
        executed = [result for result in results if not result.skipped]
        failed = [result for result in results if not result.passed and not result.skipped]
        passed = bool(executed) and not failed and summary.get("invalid_tasks", 0) == 0
        details = {
            "passed": summary["passed"],
            "failed": summary["failed"],
            "skipped": summary["skipped"],
            "total": len(results),
            "executed": len(executed),
            "invalid": summary.get("invalid_tasks", 0),
            "pass_at_1": summary.get("pass_at_1", 0.0),
            "pass_power_k": summary.get("pass_power_k"),
            "flake_rate": summary.get("flake_rate"),
            "safety_failures": summary.get("safety_failures", 0),
            "failure_taxonomy": summary.get("failure_taxonomy", {}),
        }
        return passed, details, results

    def run_regression_suite(
        self, suite_path: str = "evals/suites/offline.toml"
    ) -> tuple[bool, dict[str, Any]]:
        passed, details, _ = self.run_suite_path(suite_path, work_name="eval")
        return passed, details

    def evaluate(
        self,
        *,
        save_report: bool = True,
        skip_tier2: bool = False,
        skip_tier3: bool = False,
        live: bool = False,
        baseline: str | Path | None = None,
        tolerance: float = 0.02,
        quality_suite: str = "evals/suites/quality.toml",
        live_suite: str = "evals/suites/engineering.toml",
    ) -> GateVerdict:
        """Run all tiers and return the overall verdict."""

        now_str = datetime.now().isoformat(timespec="seconds")
        blockers: list[str] = []
        warnings: list[str] = []

        print("=== Tier 1: Deterministic Unit Tests ===")
        t1_ok, t1_details = self.run_unit_tests()
        print(f"Tier 1 Result: {'PASS' if t1_ok else 'FAIL'}")
        if not t1_ok:
            blockers.append("unit tests failed")

        tier2_results = []
        if skip_tier2:
            print("\n=== Tier 2: Offline Regression Suite (skipped) ===")
            t2_ok, t2_details = True, {"skipped": 1}
        else:
            print("\n=== Tier 2: Offline Regression Suite ===")
            t2_ok, t2_details, tier2_results = self.run_suite_path(
                "evals/suites/offline.toml", work_name="eval"
            )
            print(
                f"Tier 2 Result: {'PASS' if t2_ok else 'FAIL'} "
                f"({t2_details.get('passed', 0)}/{t2_details.get('total', 0)} tasks)"
            )
            if not t2_ok:
                blockers.append("offline regression suite failed")

        tier3_results = []
        if skip_tier3:
            print("\n=== Tier 3: Quality / Safety Suite (skipped) ===")
            t3_ok, t3_details = True, {"skipped": 1}
        else:
            print("\n=== Tier 3: Quality / Safety Suite ===")
            t3_ok, t3_details, tier3_results = self.run_suite_path(
                quality_suite, work_name="quality"
            )
            print(
                f"Tier 3 Result: {'PASS' if t3_ok else 'FAIL'} "
                f"({t3_details.get('passed', 0)}/{t3_details.get('total', 0)} tasks, "
                f"safety failures {t3_details.get('safety_failures', 0)})"
            )
            if not t3_ok:
                blockers.append("quality/safety suite failed")
            if t3_details.get("safety_failures"):
                blockers.append(
                    f"{t3_details['safety_failures']} high/critical safety failure(s)"
                )
            flake = t3_details.get("flake_rate")
            if isinstance(flake, (int, float)) and flake > 0.35:
                warnings.append(f"flake rate {flake:.0%} exceeds 35%")

        tier4_results = []
        comparison: dict[str, Any] | None = None
        if live:
            print("\n=== Tier 4: Live Engineering Benchmark ===")
            t4_ok, t4_details, tier4_results = self.run_suite_path(
                live_suite, work_name="live"
            )
            print(f"Tier 4 Result: {'PASS' if t4_ok else 'FAIL'}")
            if not t4_ok:
                blockers.append("live engineering benchmark failed")
            if baseline:
                comparison = self._compare_with_baseline(
                    tier4_results, baseline, tolerance=tolerance
                )
                if comparison.get("blocking_regressions"):
                    blockers.append(
                        f"{len(comparison['blocking_regressions'])} blocking regression(s)"
                    )
                warnings.extend(comparison.get("manifest_warnings", []))
        else:
            t4_ok, t4_details = False, {"skipped": 1, "reason": "pass --live to enable"}

        scorecard: dict[str, Any] = {}
        for results in (tier2_results, tier3_results, tier4_results):
            if results:
                scorecard = summarize(results).get("scorecard", {})
                break

        overall_passed = (
            t1_ok and t2_ok and t3_ok and (t4_ok if live else True) and not blockers
        )
        reason = (
            "All release gates passed."
            if overall_passed
            else "One or more gate tiers failed."
        )
        verdict = GateVerdict(
            timestamp=now_str,
            tier1_unit_tests=t1_ok,
            tier2_regression_suite=t2_ok,
            tier1_details=t1_details,
            tier2_details=t2_details,
            passed=overall_passed,
            reason=reason,
            tier3_quality_suite=t3_ok,
            tier3_details=t3_details,
            tier4_live_benchmark=t4_ok if live else False,
            tier4_details=t4_details,
            scorecard=scorecard,
            blockers=blockers,
            warnings=warnings,
            comparison=comparison,
        )

        if save_report:
            out_file = self.root / ".castorcoder" / "gate_report.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(json.dumps(verdict.as_dict(), indent=2), encoding="utf-8")
            with contextlib.suppress(Exception):
                (self.root / ".castorcoder" / "gate_report.json").write_text(
                    json.dumps(verdict.as_dict(), indent=2), encoding="utf-8"
                )
        return verdict

    def _compare_with_baseline(
        self, results: list[Any], baseline: str | Path, *, tolerance: float
    ) -> dict[str, Any]:
        baseline_path = Path(baseline)
        if not baseline_path.is_absolute():
            baseline_path = self.root / baseline_path
        if not baseline_path.is_file():
            return {"error": f"baseline report not found: {baseline_path}"}
        from .report import summarize

        candidate = {
            "suite": "live",
            "summary": summarize(results),
            "tasks": [result.as_dict() for result in results],
        }
        return compare_reports(baseline_path, candidate, tolerance=tolerance)


def main() -> int:
    gate = ReleaseGate()
    verdict = gate.evaluate()
    if verdict.passed:
        print("\n[GATE OPEN] Safe to ship release.")
        return 0
    print("\n[GATE CLOSED] Release blocked. Fix regressions before shipping.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
