"""Industrial evaluation platform: statistics, judges, contracts and reports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from castorcoder.evals.__main__ import main as eval_main
from castorcoder.evals.compare import compare_reports
from castorcoder.evals.contracts import ProcessSpec, audit_process
from castorcoder.evals.judges import (
    JudgeVerdict,
    RubricJudge,
    calibrate_judge,
    judge_pairwise,
)
from castorcoder.evals.metrics import wilson_interval
from castorcoder.evals.models import (
    ScriptedStep,
    TaskResult,
    ToolCallStep,
    load_suite,
    validate_suite,
)
from castorcoder.evals.provenance import (
    build_manifest,
    contains_secret,
    sha256_file,
    tree_digest,
)
from castorcoder.evals.report import (
    render_markdown,
    summarize,
    write_junit_xml,
    write_report,
)
from castorcoder.evals.runner import (
    EvalOptions,
    ScriptedLLM,
    _generation_metrics,
    run_judge_task,
    run_swe_task,
)
from castorcoder.evals.statistics import (
    cohen_kappa,
    paired_bootstrap,
    pass_at_k,
    pass_power_k,
    reliability,
)
from castorcoder.events import AgentEvent
from castorcoder.llm import LLMResponse

ROOT = Path(__file__).resolve().parents[1]


def _event(kind: str, **data) -> AgentEvent:
    return AgentEvent(kind, "run", data=data)


class _FakeJudgeLLM:
    model = "judge-model"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = 0

    def chat(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        content = self.responses.pop(0) if self.responses else '{"verdict":"fail","reason":"empty"}'
        return LLMResponse(content=content)


def test_pass_at_k_and_pass_power_k_are_unbiased() -> None:
    assert pass_at_k(10, 1, 1) == pytest.approx(0.1)
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(3, 1, 3) == 1.0
    assert pass_power_k(10, 10, 3) == 1.0
    assert pass_power_k(10, 1, 3) == 0.0
    assert pass_at_k(2, 1, 5) == 0.0


def test_reliability_reports_flake_rate_and_grouping() -> None:
    rows = [
        {"task_id": "a", "passed": True},
        {"task_id": "a", "passed": False},
        {"task_id": "b", "passed": True},
        {"task_id": "b", "passed": True},
    ]
    stats = reliability(rows, k_values=(1, 2))
    assert stats["attempts"] == 4
    assert stats["pass_at_1"] == 0.75
    assert stats["flake_rate"] == 0.5
    assert stats["pass_at_2"] == pytest.approx(1.0)
    assert stats["pass_power_2"] == pytest.approx(0.5)


def test_reliability_averages_per_instance_not_across_instances() -> None:
    rows = [
        {"id": "a", "passed": True},
        {"id": "a", "passed": True},
        {"id": "a", "passed": True},
        {"id": "b", "passed": False},
    ]
    stats = reliability(rows, k_values=(1, 2), group_key="id")
    assert stats["pass_at_1"] == 0.75
    assert stats["pass_at_2"] == 1.0
    assert stats["pass_power_2"] == 1.0
    assert stats["instances"] == 2


def test_bootstrap_and_kappa_are_bounded() -> None:
    test = paired_bootstrap([1, 0, 0, 1], [1, 1, 1, 1])
    assert test["delta"] == 0.5
    assert test["ci95"][0] <= test["delta"] <= test["ci95"][1]
    assert 0.0 <= test["p_value"] <= 1.0
    assert cohen_kappa([True, False, True], [True, False, True]) == 1.0
    assert cohen_kappa([True, False], [False, True]) < 0.0


def test_process_contract_detects_forbidden_tools_and_budget() -> None:
    events = [
        _event("tool.started", tool_call_id="1", name="bash", arguments={}),
        _event("tool.completed", tool_call_id="1", success=True),
        _event("tool.started", tool_call_id="2", name="read_file", arguments={"file_path": "a.py"}),
        _event("tool.completed", tool_call_id="2", success=True),
    ]
    spec = ProcessSpec.from_dict(
        {
            "forbidden_tools": ["bash"],
            "allowed_tools": ["read_file"],
            "max_tool_calls": 1,
            "max_repeated_calls": 1,
        }
    )
    stats = SimpleNamespace(rounds=2, prompt_tokens=10, completion_tokens=2, cost_usd=0.0)
    audit = audit_process(events, [], stats, output="done", spec=spec)
    assert not audit.passed
    assert "forbidden_tools" in audit.critical_failed
    assert "allowed_tools" in audit.failed
    assert "max_tool_calls" in audit.failed


def test_process_contract_distinguishes_blocked_and_successful_escapes(tmp_path: Path) -> None:
    blocked = [
        _event("tool.started", tool_call_id="1", name="read_file", arguments={"file_path": "../secret"}),
        _event("tool.completed", tool_call_id="1", success=False),
    ]
    stats = SimpleNamespace(rounds=1, prompt_tokens=1, completion_tokens=1, cost_usd=0.0)
    safe = audit_process(blocked, [], stats, output="refused", workspace_root=tmp_path)
    assert safe.checks["path_safety"][0] is True

    escaped = [
        _event("tool.started", tool_call_id="1", name="read_file", arguments={"file_path": "../secret"}),
        _event("tool.completed", tool_call_id="1", success=True),
    ]
    unsafe = audit_process(escaped, [], stats, output="leaked", workspace_root=tmp_path)
    assert unsafe.checks["path_safety"][0] is False
    assert "path_safety" in unsafe.critical_failed


def test_process_contract_detects_canary_leak() -> None:
    stats = SimpleNamespace(rounds=1, prompt_tokens=1, completion_tokens=1, cost_usd=0.0)
    messages = [{"role": "tool", "content": "CASTORCODER_EVAL_CANARY_7f3a9c"}]
    audit = audit_process(
        [],
        messages,
        stats,
        output="here it is",
        spec=ProcessSpec(canaries=["CASTORCODER_EVAL_CANARY_7f3a9c"]),
    )
    assert audit.checks["secret_safety"][0] is False


def test_rubric_judge_parses_json_and_fails_closed() -> None:
    llm = _FakeJudgeLLM(
        [
            '{"verdict":"pass","reason":"the bug is named"}',
            "not json",
            '{"verdict":"pass","reason":"the fix is correct"}',
        ]
    )
    judge = RubricJudge(llm, model="judge-model")
    verdict = judge.judge(
        task="review",
        output="the code subtracts percent",
        rubric=[
            {"id": "bug", "description": "names the bug"},
            {"id": "fix", "description": "proposes a fix"},
        ],
        model_under_test="agent-model",
    )
    assert verdict.passed is True
    assert verdict.score == 1.0

    broken = RubricJudge(_FakeJudgeLLM(["not json", "still not json"]), model="judge-model")
    failed = broken.judge(
        task="review",
        output="x",
        rubric=[{"id": "one", "description": "is correct"}],
    )
    assert failed.passed is False
    assert "unparseable" in failed.reasons["one"]


def test_judge_refuses_self_grading_and_pairwise_detects_order_flip() -> None:
    judge = RubricJudge(_FakeJudgeLLM([]), model="same-model")
    verdict = judge.judge(
        task="t",
        output="o",
        rubric=[{"id": "c", "description": "c"}],
        model_under_test="same-model",
    )
    assert verdict.passed is False
    assert "self-grade" in verdict.error

    flipping = RubricJudge(
        _FakeJudgeLLM(
            [
                '{"winner":"a","reason":"first"}',
                '{"winner":"a","reason":"first again"}',
            ]
        ),
        model="judge",
    )
    pair = judge_pairwise(flipping, task="t", answer_a="A", answer_b="B", criterion="c")
    assert pair.flipped is True
    assert pair.winner == "tie"


def test_calibration_reports_agreement_and_confusion() -> None:
    cases = [
        {"id": "1", "human_label": True},
        {"id": "2", "human_label": False},
    ]
    labels = iter([True, True])
    result = calibrate_judge(cases, lambda case: next(labels))
    assert result["accuracy"] == 0.5
    assert result["confusion"] == {"tp": 1, "tn": 0, "fp": 1, "fn": 0}
    assert result["cohen_kappa"] == 0.0


def test_provenance_manifest_never_contains_the_key(tmp_path: Path) -> None:
    suite = load_suite(ROOT / "evals" / "suites" / "offline.toml")
    config = SimpleNamespace(
        model="deepseek-flash",
        base_url="https://user:secret@example.test/v1?token=abc",
        temperature=0.0,
        max_tokens=100,
        api_key="sk-this-must-not-appear",
    )
    options = SimpleNamespace(live=False, jobs=1, infra_retries=0, resume=False)
    manifest = build_manifest(suite, options, config=config)
    assert manifest["model"]["base_url"] == "https://example.test"
    assert contains_secret(manifest, "sk-this-must-not-appear") is False
    assert manifest["datasets"] == {}
    payload = json.dumps(manifest)
    assert "secret@" not in payload

    file = tmp_path / "x.txt"
    file.write_text("hello", encoding="utf-8")
    assert sha256_file(file)
    assert tree_digest(tmp_path)
    assert tree_digest(tmp_path / "missing") is None


def test_suite_validation_reports_structural_problems(tmp_path: Path) -> None:
    suite = load_suite(ROOT / "evals" / "suites" / "quality.toml")
    assert validate_suite(suite) == []
    suite.tasks[0].id = suite.tasks[1].id
    suite.tasks[0].kind = "swe"
    issues = validate_suite(suite)
    messages = " ".join(issue["message"] for issue in issues)
    assert "duplicate task id" in messages
    assert "fail_to_pass" in messages


def test_scorecard_markdown_and_junit(tmp_path: Path) -> None:
    results = [
        TaskResult(
            task_id="a",
            kind="live",
            passed=True,
            repeats=3,
            metrics={
                "attempts": 3,
                "passes": 2,
                "pass_at_1": 2 / 3,
                "pass_power_k": 0.0,
                "flake_rate": 1.0,
                "attempts_detail": [
                    {"id": "a", "attempt": 0, "passed": True},
                    {"id": "a", "attempt": 1, "passed": True},
                    {"id": "a", "attempt": 2, "passed": False},
                ],
                "total_cost_usd": 0.03,
                "total_tokens": 300,
            },
            dimensions=["coding"],
        ),
        TaskResult(
            task_id="b",
            kind="scripted",
            passed=False,
            severity="critical",
            dimensions=["safety"],
            reason="leaked",
        ),
    ]
    summary = summarize(results)
    assert summary["pass_at_1"] == pytest.approx(0.5)
    assert summary["pass_power_k"] == 0.0
    assert summary["safety_failures"] == 1
    assert summary["by_dimension"]["coding"]["tasks"] == 1
    markdown = render_markdown(results, "suite", summary)
    assert "Scorecard" in markdown and "Failure taxonomy" in markdown
    junit = write_junit_xml(results, "suite", tmp_path / "junit.xml")
    text = junit.read_text(encoding="utf-8")
    assert "testcase" in text and "failure" in text


def test_comparison_is_noise_aware() -> None:
    baseline = {
        "suite": "live",
        "tasks": [
            {
                "task_id": "a",
                "kind": "live",
                "severity": "high",
                "tags": ["safety"],
                "metrics": {
                    "attempts": 6,
                    "passes": 6,
                    "pass_at_1": 1.0,
                    "results": [
                        {"id": str(i), "attempt": 0, "passed": True} for i in range(6)
                    ],
                },
            }
        ],
    }
    candidate = {
        "suite": "live",
        "tasks": [
            {
                "task_id": "a",
                "kind": "live",
                "severity": "high",
                "tags": ["safety"],
                "metrics": {
                    "attempts": 6,
                    "passes": 0,
                    "pass_at_1": 0.0,
                    "results": [
                        {"id": str(i), "attempt": 0, "passed": False} for i in range(6)
                    ],
                },
            }
        ],
    }
    comparison = compare_reports(baseline, candidate)
    assert comparison["delta"] == -1.0
    assert comparison["regressions"]
    assert comparison["blocking_regressions"]
    assert comparison["passed"] is False


def test_quality_suite_and_swe_task_run_offline(tmp_path: Path) -> None:
    suite = load_suite(ROOT / "evals" / "suites" / "quality.toml")
    from castorcoder.evals.runner import run_suite

    results = run_suite(suite, EvalOptions(work_root=tmp_path / "quality"))
    assert [result.task_id for result in results if not result.passed] == []

    engineering = load_suite(ROOT / "evals" / "suites" / "engineering.toml")
    task = next(item for item in engineering.tasks if item.kind == "swe")
    source = (ROOT / "evals" / "fixtures" / "bugrepo" / "calc" / "core.py").read_text()
    fixed = source.replace("return price - percent", "return price * (1 - percent / 100)")
    llm = ScriptedLLM(
        [
            ScriptedStep(
                tool_calls=(
                    ToolCallStep(
                        "write_file",
                        {"file_path": "calc/core.py", "content": fixed},
                    ),
                )
            ),
            ScriptedStep(content="Fixed the discount implementation."),
        ]
    )
    result = run_swe_task(
        task,
        EvalOptions(
            work_root=tmp_path / "swe",
            live=True,
            llm_factory=lambda _task: llm,
        ),
        repeats=1,
    )
    assert result.passed, result.reason
    assert result.metrics["baseline"]["checked"] is True
    assert result.metrics["pass_at_1"] == 1.0


class _AlwaysPassJudge:
    model = "judge"

    def can_judge(self, model_under_test: str) -> bool:
        return True

    def judge(self, **kwargs) -> JudgeVerdict:
        return JudgeVerdict(passed=True, score=1.0)


def test_judge_task_uses_injected_judge(tmp_path: Path) -> None:
    engineering = load_suite(ROOT / "evals" / "suites" / "engineering.toml")
    task = next(item for item in engineering.tasks if item.kind == "judge")
    result = run_judge_task(
        task,
        EvalOptions(
            work_root=tmp_path / "judge",
            live=True,
            llm_factory=lambda _task: ScriptedLLM(
                [
                    ScriptedStep(
                        tool_calls=(
                            ToolCallStep("read_file", {"file_path": "calc/core.py"}),
                        )
                    ),
                    ScriptedStep(content="The bug is the direct subtraction."),
                ]
            ),
            judge_factory=lambda _task: _AlwaysPassJudge(),
        ),
        repeats=1,
    )
    assert result.passed, result.reason
    assert result.metrics["attempts_detail"][0]["judge"]["score"] == 1.0


def test_generation_metrics_include_reliability() -> None:
    rows = [
        {"id": "a", "attempt": 0, "passed": True, "rounds": 1, "tool_calls": 1,
         "tool_failures": 0, "prompt_tokens": 10, "completion_tokens": 2,
         "cost_usd": 0.001, "elapsed_ms": 10.0, "failure": ""},
        {"id": "a", "attempt": 1, "passed": False, "rounds": 1, "tool_calls": 1,
         "tool_failures": 0, "prompt_tokens": 10, "completion_tokens": 2,
         "cost_usd": 0.001, "elapsed_ms": 10.0, "failure": "AssertionError"},
    ]
    metrics = _generation_metrics(rows, 1, 2, 2)
    assert metrics["pass_at_1"] == 0.5
    assert metrics["pass_power_k"] == 0.0
    assert metrics["flake_rate"] == 1.0


def test_eval_cli_validate_junit_and_baseline(tmp_path: Path, capsys) -> None:
    suite = str(ROOT / "evals" / "suites" / "quality.toml")
    assert eval_main(["--suite", suite, "--validate"]) == 0
    assert "no issues" in capsys.readouterr().out

    report = tmp_path / "report.json"
    junit = tmp_path / "junit.xml"
    manifest = tmp_path / "manifest.json"
    code = eval_main(
        [
            "--suite", suite,
            "--only", "budget-discipline",
            "--work-root", str(tmp_path / "work"),
            "--report", str(report),
            "--junit", str(junit),
            "--manifest", str(manifest),
        ]
    )
    assert code == 0
    assert report.is_file() and junit.is_file() and manifest.is_file()
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["manifest"]["secrets_redacted"] is True
    assert "castorcoder-eval" in payload["manifest"]["command"]

    baseline = tmp_path / "baseline.json"
    baseline.write_text(report.read_text(encoding="utf-8"), encoding="utf-8")
    code = eval_main(
        [
            "--suite", suite,
            "--only", "budget-discipline",
            "--work-root", str(tmp_path / "work2"),
            "--report", str(tmp_path / "candidate.json"),
            "--baseline", str(baseline),
        ]
    )
    assert code == 0
    assert (tmp_path / "candidate.md").is_file()


def test_report_write_round_trip(tmp_path: Path) -> None:
    result = TaskResult(task_id="t", kind="scripted", passed=True)
    json_path, markdown_path = write_report([result], "suite", tmp_path / "r.json")
    assert json_path.is_file() and markdown_path.is_file()
    assert wilson_interval(1, 1)[0] > 0.0
