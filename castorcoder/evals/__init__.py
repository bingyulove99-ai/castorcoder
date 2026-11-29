"""Local, reproducible evaluation harness for CastorCoder."""

from .compare import compare_reports, render_comparison
from .contracts import ProcessSpec, audit_process
from .judges import JudgeVerdict, RubricJudge, calibrate_judge, judge_pairwise
from .metrics import evaluate_ranking, gold_matches_code, gold_matches_memory
from .models import EvalSuite, EvalTask, ScriptedStep, TaskResult, load_suite, validate_suite
from .provenance import build_manifest, write_manifest
from .report import print_summary, summarize, write_junit_xml, write_report
from .runner import EvalOptions, run_suite
from .statistics import pass_at_k, pass_power_k, reliability

__all__ = [
    "EvalOptions",
    "EvalSuite",
    "EvalTask",
    "JudgeVerdict",
    "ProcessSpec",
    "RubricJudge",
    "ScriptedStep",
    "TaskResult",
    "audit_process",
    "build_manifest",
    "calibrate_judge",
    "compare_reports",
    "evaluate_ranking",
    "gold_matches_code",
    "gold_matches_memory",
    "judge_pairwise",
    "load_suite",
    "pass_at_k",
    "pass_power_k",
    "print_summary",
    "reliability",
    "render_comparison",
    "run_suite",
    "summarize",
    "validate_suite",
    "write_junit_xml",
    "write_manifest",
    "write_report",
]
