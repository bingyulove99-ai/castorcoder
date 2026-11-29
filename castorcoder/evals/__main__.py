"""Command line entry point: ``python -m castorcoder.evals``."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .compare import compare_reports, render_comparison
from .judges import calibrate_judge, judge_from_config
from .models import load_suite, validate_suite
from .provenance import build_manifest, write_manifest
from .report import print_summary, write_junit_xml, write_report
from .runner import EvalOptions, run_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="castorcoder-eval",
        description="Run local, reproducible CastorCoder evaluations.",
    )
    parser.add_argument(
        "--suite",
        default="evals/suites/offline.toml",
        help="Path to an evaluation suite (TOML or JSON)",
    )
    parser.add_argument("--only", nargs="*", default=[], help="Only run these task ids")
    parser.add_argument("--tag", nargs="*", default=[], help="Only run tasks with these tags")
    parser.add_argument(
        "--ids",
        nargs="*",
        default=[],
        help="Only run these dataset instance ids (generation tasks)",
    )
    parser.add_argument("--repeats", type=int, default=None, help="Override repeats per task")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable live model tasks (also requires CASTORCODER_EVAL_LIVE=1)",
    )
    parser.add_argument(
        "--work-root",
        default=".tmp/evals",
        help="Directory for temporary fixture copies and databases",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel workers for dataset-backed generation benchmarks",
    )
    parser.add_argument(
        "--infra-retries",
        type=int,
        default=2,
        help="Retries for connection/API failures in generation benchmarks",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a generation benchmark from its per-attempt checkpoint",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=".tmp/evals/checkpoints",
        help="Per-attempt checkpoint directory for generation benchmarks",
    )
    parser.add_argument("--report", default=None, help="Report path (JSON; Markdown is written too)")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Reproducibility manifest path (default: beside the JSON report)",
    )
    parser.add_argument(
        "--artifacts",
        default=None,
        help="Directory for sanitized per-task artifacts",
    )
    parser.add_argument("--junit", default=None, help="Write a JUnit XML result file")
    parser.add_argument("--baseline", default=None, help="Compare against a previous JSON report")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Return non-zero when the baseline comparison finds a regression",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Absolute pass@1 change treated as noise (default 0.02)",
    )
    parser.add_argument(
        "--min-pass-at-1",
        type=float,
        default=None,
        help="Fail the run when aggregate pass@1 is below this value",
    )
    parser.add_argument(
        "--max-flake-rate",
        type=float,
        default=None,
        help="Fail the run when the weighted flake rate exceeds this value",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="Run one deterministic shard, e.g. 1/4 (1-indexed)",
    )
    parser.add_argument("--validate", action="store_true", help="Validate the suite and exit")
    parser.add_argument(
        "--calibrate-judge",
        default=None,
        metavar="CASES.json",
        help="Measure a rubric judge against human labels and write JSON to stdout",
    )
    parser.add_argument(
        "--judge-model",
        default="",
        help="Judge model for --calibrate-judge (must differ from the model under test)",
    )
    parser.add_argument(
        "--min-kappa",
        type=float,
        default=0.6,
        help="Calibration gate for Cohen's kappa (default 0.6)",
    )
    parser.add_argument("--list", action="store_true", help="List tasks and exit")
    parser.add_argument("--verbose", action="store_true", help="Print per-task status")
    args = parser.parse_args(argv)

    if args.calibrate_judge:
        return _calibrate_judge(args)

    try:
        suite = load_suite(args.suite)
    except FileNotFoundError as exc:
        print(f"{exc}\nRun from the CastorCoder repository or pass --suite explicitly.")
        return 2
    issues = validate_suite(suite)
    errors = [issue for issue in issues if issue["level"] == "error"]
    if args.validate:
        for issue in issues:
            print(
                f"[{issue['level'].upper()}] {issue['task_id']}: {issue['message']}"
            )
        if not issues:
            print(f"{len(suite.tasks)} task(s) validated; no issues found.")
        return 1 if errors else 0
    if errors:
        print("Suite validation errors (run --validate for details):")
        for issue in errors:
            print(f"  [ERROR] {issue['task_id']}: {issue['message']}")
        return 2
    for issue in issues:
        print(f"[WARN] {issue['task_id']}: {issue['message']}")

    if args.list:
        for task in suite.tasks:
            print(
                f"{task.id}\t{task.kind}\t{','.join(task.tags)}\t"
                f"{','.join(task.dimensions)}"
            )
        return 0

    only = set(args.only)
    if args.shard:
        shard_ids = _shard_ids(suite, args.shard)
        only = only & shard_ids if only else shard_ids

    started = time.time()
    options = EvalOptions(
        only=only,
        ids=set(args.ids),
        tags=set(args.tag),
        repeats=args.repeats,
        live=args.live,
        work_root=Path(args.work_root),
        verbose=args.verbose,
        jobs=max(1, args.jobs),
        infra_retries=max(0, args.infra_retries),
        resume=args.resume,
        checkpoint_dir=Path(args.checkpoint_dir),
        artifacts_dir=Path(args.artifacts) if args.artifacts else None,
    )
    results = run_suite(suite, options)
    print_summary(results, suite.name)

    report = args.report or (
        f"evals/results/eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    config = None
    if args.live:
        from ..config import Config

        config = Config.from_env()
    manifest = build_manifest(
        suite,
        options,
        config=config,
        started_at=started,
        duration_ms=(time.time() - started) * 1000,
        command=" ".join(["castorcoder-eval", *[str(item) for item in (argv or [])]]),
    )
    comparison = None
    if args.baseline:
        comparison = compare_reports(
            args.baseline,
            {"suite": suite.name, "tasks": [result.as_dict() for result in results]},
            tolerance=args.tolerance,
        )
        print("\n" + render_comparison(comparison))
    json_path, markdown_path = write_report(
        results,
        suite.name,
        report,
        manifest=manifest,
        comparison=comparison,
    )
    manifest_path = Path(args.manifest) if args.manifest else json_path.with_suffix(".manifest.json")
    write_manifest(manifest, manifest_path)
    print(f"\nReports: {json_path}, {markdown_path}, and {manifest_path}")
    if args.junit:
        junit_path = write_junit_xml(results, suite.name, args.junit)
        print(f"JUnit: {junit_path}")

    from .report import summarize

    summary = summarize(results)
    failed = [
        result
        for result in results
        if not result.passed and not result.skipped and not result.benchmark
    ]
    invalid = [result for result in results if result.invalid]
    flaky = (
        summary.get("flake_rate") is not None
        and args.max_flake_rate is not None
        and float(summary["flake_rate"]) > args.max_flake_rate
    )
    below_floor = (
        args.min_pass_at_1 is not None
        and summary["pass_at_1"] < args.min_pass_at_1
    )
    blocked_comparison = bool(
        args.fail_on_regression
        and comparison
        and (comparison.get("blocking_regressions") or comparison.get("regressions"))
    )
    if failed or invalid or flaky or below_floor or blocked_comparison:
        if flaky:
            print(
                f"[FAIL] flake rate {summary['flake_rate']:.1%} exceeds "
                f"{args.max_flake_rate:.1%}"
            )
        if below_floor:
            print(
                f"[FAIL] pass@1 {summary['pass_at_1']:.1%} is below "
                f"{args.min_pass_at_1:.1%}"
            )
        if blocked_comparison:
            print("[FAIL] baseline comparison found a regression")
    if failed or invalid or flaky or below_floor or blocked_comparison:
        return 1
    return 0


def _shard_ids(suite, value: str) -> set[str]:
    try:
        index_text, count_text = value.split("/", 1)
        index = int(index_text)
        count = int(count_text)
    except (ValueError, AttributeError):
        raise SystemExit("--shard must look like 1/4") from None
    if count < 1 or not 1 <= index <= count:
        raise SystemExit("--shard index must be between 1 and the shard count")
    return {
        task.id
        for position, task in enumerate(suite.tasks)
        if position % count == index - 1
    }


def _calibrate_judge(args) -> int:
    from ..config import Config

    cases = json.loads(Path(args.calibrate_judge).read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        print("calibration file must contain a JSON list")
        return 2
    config = Config.from_env()
    try:
        judge = judge_from_config(config, args.judge_model)
    except ValueError as exc:
        print(str(exc))
        return 2

    def judge_case(case: dict) -> object:
        return judge.judge(
            task=str(case.get("task") or case.get("prompt") or ""),
            output=str(case.get("output") or case.get("answer") or ""),
            rubric=case.get("rubric") or [
                {
                    "id": "overall",
                    "description": str(
                        case.get("criterion")
                        or "The answer satisfies the task and is supported by evidence."
                    ),
                }
            ],
            trajectory=str(case.get("trajectory") or ""),
            reference=str(case.get("reference") or ""),
            model_under_test=str(case.get("model_under_test") or config.model),
            threshold=float(case.get("threshold", 0.5)),
        )

    result = calibrate_judge(cases, judge_case, threshold=0.5)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["cohen_kappa"] >= args.min_kappa else 1


if __name__ == "__main__":
    raise SystemExit(main())
