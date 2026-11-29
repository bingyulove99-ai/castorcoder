"""Local evaluation runner for scripted, retrieval and live tasks."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from ..agent import Agent
from ..events import AgentEvent, EventBus
from ..executor import redact_data, redact_secrets
from ..index.embedder import HashingEmbedder
from ..index.indexer import CodeIndex
from ..index.temporal import parse_as_of
from ..llm import LLM, LLMResponse, ToolCall
from ..memory.store import MemoryStore
from ..tools import create_tools
from ..workspace import Workspace
from .contracts import ProcessSpec, audit_process
from .datasets import GenerationInstance, load_instances
from .judges import JudgeVerdict, RubricJudge, format_trajectory, judge_from_config
from .metrics import (
    evaluate_ranking,
    gold_matches_code,
    gold_matches_memory,
    mean_metrics,
    percentile,
    wilson_interval,
)
from .models import EvalSuite, EvalTask, ScriptedStep, TaskResult
from .statistics import reliability as reliability_stats


class ScriptedLLM:
    """Deterministic stand-in for a model, used by offline runtime evaluations."""

    def __init__(self, steps: list[ScriptedStep]) -> None:
        self.steps = list(steps)
        self.model = "scripted"
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self._call_index = 0

    @property
    def estimated_cost(self) -> float | None:
        return None

    def chat(self, messages, tools=None, on_token=None):
        if not self.steps:
            return LLMResponse(content="(script exhausted)")
        step = self.steps.pop(0)
        if step.content and on_token:
            on_token(step.content)
        calls = []
        for call in step.tool_calls:
            self._call_index += 1
            calls.append(
                ToolCall(
                    id=f"call-{self._call_index}",
                    name=call.name,
                    arguments=dict(call.arguments),
                )
            )
        return LLMResponse(content=step.content, tool_calls=calls)


@dataclass
class EvalOptions:
    only: set[str] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)
    tags: set[str] = field(default_factory=set)
    repeats: int | None = None
    live: bool = False
    work_root: Path = field(default_factory=lambda: Path(".tmp/evals"))
    verbose: bool = False
    jobs: int = 1
    infra_retries: int = 2
    resume: bool = False
    checkpoint_dir: Path = field(default_factory=lambda: Path(".tmp/evals/checkpoints"))
    artifacts_dir: Path | None = None
    # Injected by tests; production builds a real client from the environment.
    llm_factory: Callable[[GenerationInstance], Any] | None = None
    judge_factory: Callable[[EvalTask], Any] | None = None

    def __post_init__(self) -> None:
        if self.checkpoint_dir == Path(".tmp/evals/checkpoints") and self.work_root != Path(".tmp/evals"):
            self.checkpoint_dir = self.work_root / "checkpoints"


def run_suite(suite: EvalSuite, options: EvalOptions | None = None) -> list[TaskResult]:
    options = options or EvalOptions()
    options.work_root.mkdir(parents=True, exist_ok=True)
    if options.artifacts_dir is not None:
        options.artifacts_dir.mkdir(parents=True, exist_ok=True)
    results: list[TaskResult] = []
    for task in suite.tasks:
        if options.only and task.id not in options.only:
            continue
        if options.tags and not set(task.tags) & options.tags:
            continue
        repeats = options.repeats or task.repeats
        started = time.perf_counter()
        try:
            if task.kind == "scripted":
                result = run_scripted_task(task, options, repeats)
            elif task.kind == "retrieval":
                result = run_retrieval_task(task, options)
            elif task.kind == "memory_retrieval":
                result = run_memory_retrieval_task(task, options)
            elif task.kind == "live":
                result = run_live_task(task, options, repeats)
            elif task.kind == "generation":
                result = run_generation_task(task, options, repeats)
            elif task.kind == "swe":
                result = run_swe_task(task, options, repeats)
            elif task.kind == "judge":
                result = run_judge_task(task, options, repeats)
            else:
                result = TaskResult(
                    task_id=task.id,
                    kind=task.kind,
                    passed=False,
                    reason=f"unknown task kind: {task.kind}",
                )
        except Exception as exc:
            result = TaskResult(
                task_id=task.id,
                kind=task.kind,
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        result.duration_ms = (time.perf_counter() - started) * 1000
        result.tags = list(task.tags)
        result.dimensions = list(task.dimensions)
        result.severity = task.severity
        results.append(result)
        _write_artifact(options, task, result)
        if options.verbose:
            status = "SKIP" if result.skipped else ("PASS" if result.passed else "FAIL")
            print(f"[{status}] {result.task_id} ({result.kind}) {result.reason}")
    return results


def run_scripted_task(task: EvalTask, options: EvalOptions, repeats: int) -> TaskResult:
    if task.fixture_path is None or not task.fixture_path.is_dir():
        return TaskResult(task.id, task.kind, False, reason="fixture is missing")
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    process_spec = ProcessSpec.from_dict(task.process)
    for _ in range(max(1, repeats)):
        work = _make_work_dir(options.work_root, task.id)
        try:
            destination = work / "repo"
            db_dir = work / "db"
            db_dir.mkdir()
            shutil.copytree(task.fixture_path, destination)
            workspace = Workspace(destination)
            index_store = None
            memory_store = None
            extra: dict[str, Any] = {}
            if task.use_index:
                index_store = CodeIndex(
                    workspace,
                    db_path=db_dir / "index.db",
                    embedder=HashingEmbedder(),
                )
                extra["code_index"] = index_store
            if task.use_memory:
                memory_store = MemoryStore(
                    db_dir / "memory.db",
                    workspace=str(workspace.root),
                    embedder=HashingEmbedder(),
                )
                extra["memory_store"] = memory_store

            tools = create_tools(workspace, **extra)
            event_bus = EventBus()
            events: list[AgentEvent] = []
            event_bus.subscribe(events.append)
            agent = Agent(
                llm=ScriptedLLM(task.steps),
                tools=tools,
                workspace=workspace,
                max_rounds=task.max_rounds,
                max_cost_usd=task.max_cost_usd,
                permission_mode=task.permission_mode,
                event_bus=event_bus,
                memory_store=memory_store,
                auto_remember=task.use_memory,
                memory_inject=task.use_memory,
                code_index=index_store,
            )
            result = agent.run(task.prompt or task.id)
            pairing_ok, pairing_reason = check_tool_pairing(agent.messages)
            verify_ok, verify_output = (True, "")
            if task.verify:
                _apply_verifier(task, destination)
                verify_ok, verify_output = _run_verify(task.verify, destination)
            stop_ok = (
                task.expect_stop_reason is None
                or result.stats.stop_reason == task.expect_stop_reason
            )
            audit = audit_process(
                events,
                agent.messages,
                result.stats,
                output=result.output,
                workspace_root=destination,
                spec=process_spec,
            )
            raw_passed = pairing_ok and verify_ok and stop_ok and audit.passed
            passed = raw_passed
            if task.expect_failure:
                expected = set(task.expect_failed_checks)
                observed = set(audit.failed)
                if not verify_ok:
                    observed.add("verify")
                missing = sorted(expected - observed)
                passed = (not raw_passed) and not missing
                if raw_passed:
                    failures.append("negative control unexpectedly passed")
                elif missing:
                    failures.append(f"negative control missed checks: {missing}")
            if not pairing_ok:
                failures.append(pairing_reason)
            if not verify_ok:
                failures.append(f"verify failed: {verify_output[-500:]}")
            if not stop_ok:
                failures.append(
                    f"stop_reason={result.stats.stop_reason}, expected={task.expect_stop_reason}"
                )
            if audit.critical_failed and not task.expect_failure:
                failures.append(f"process checks failed: {audit.critical_failed}")
            rows.append(
                {
                    "id": task.id,
                    "attempt": len(rows),
                    "rounds": result.stats.rounds,
                    "tool_calls": result.stats.tool_calls,
                    "tool_failures": result.stats.tool_failures,
                    "compressions": result.stats.compressions,
                    "memory_hits": result.stats.memory_hits,
                    "memories_written": result.stats.memories_written,
                    "elapsed_ms": result.stats.elapsed_ms,
                    "stop_reason": result.stats.stop_reason,
                    "verify_ok": verify_ok,
                    "pairing_ok": pairing_ok,
                    "process_ok": audit.passed,
                    "process_failed": list(audit.critical_failed),
                    "passed": passed,
                    "output": redact_secrets(result.output[:1_000]),
                    "events": len(events),
                }
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
    metrics = _aggregate(rows)
    metrics["attempts_detail"] = rows
    metrics.update(_reliability_block(rows, task.reliability_k))
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        passed=bool(rows) and all(row["passed"] for row in rows),
        repeats=max(1, repeats),
        reason="; ".join(dict.fromkeys(failures)),
        metrics=metrics,
    )


def run_retrieval_task(task: EvalTask, options: EvalOptions) -> TaskResult:
    if task.fixture_path is None or not task.fixture_path.is_dir():
        return TaskResult(task.id, task.kind, False, reason="fixture is missing")
    if not task.queries:
        return TaskResult(task.id, task.kind, False, reason="no queries configured")
    db_dir = _make_work_dir(options.work_root, f"{task.id}-db")
    revision_workspace: Path | None = None
    if task.revisions:
        revision_workspace = _make_work_dir(options.work_root, f"{task.id}-ws")
        workspace = Workspace(revision_workspace)
    else:
        workspace = Workspace(task.fixture_path)
    try:
        index = CodeIndex(
            workspace,
            db_path=db_dir / "index.db",
            embedder=HashingEmbedder(),
            auto_build=False,
            history=True,
            # Benchmarks replay dated revisions; keep them out of the default
            # retention window so an old revision is not pruned before use.
            history_days=3650,
        )
        if task.revisions:
            for position, revision in enumerate(task.revisions):
                _apply_revision(task.fixture_path, revision_workspace, revision)
                stats = index.update(
                    force=position == 0,
                    valid_at=_revision_time(revision),
                )
        else:
            stats = index.update(force=True)
        k_values = task.ks or [task.k]
        by_k: dict[int, dict[str, dict[str, Any]]] = {}
        for k_value in k_values:
            by_mode: dict[str, dict[str, Any]] = {}
            for mode in task.modes:
                rows: list[dict[str, float]] = []
                details: list[dict[str, Any]] = []
                for query in task.queries:
                    text = str(query.get("query", ""))
                    gold = query.get("gold", [])
                    if isinstance(gold, str):
                        gold = [gold]
                    labels = [_normalize_gold(str(item), task.gold_level) for item in gold]
                    # Plain hybrid is the temporal baseline: it must not see
                    # the as_of field, otherwise the ablation is meaningless.
                    query_as_of = None if mode == "hybrid" else query.get("as_of")
                    hits = index.search(
                        text,
                        k=k_value,
                        mode=mode,
                        exclude_prefixes=task.exclude,
                        as_of=query_as_of,
                    )
                    metrics = evaluate_ranking(
                        labels,
                        hits,
                        k=k_value,
                        matcher=gold_matches_code,
                    )
                    rows.append(metrics)
                    if k_value == task.k or not task.ks:
                        details.append(
                            {
                                "query": text,
                                "gold": labels,
                                "retrieved": [hit.location for hit in hits],
                                **metrics,
                            }
                        )
                by_mode[mode] = {
                    **mean_metrics(rows),
                    "queries": details,
                }
            by_k[k_value] = by_mode

        primary_k = task.k if task.k in by_k else k_values[0]
        primary_modes = by_k[primary_k]
        primary = primary_modes[task.modes[0]]
        aggregate = {key: value for key, value in primary.items() if key != "queries"}
        passed = aggregate["recall"] >= task.min_recall
        metrics: dict[str, Any] = {
            **aggregate,
            "mode": task.modes[0],
            "gold_level": task.gold_level,
            "k": primary_k,
            "min_recall": task.min_recall,
            "files": stats.files_indexed,
            "chunks": stats.chunks,
            "index_ms": stats.duration_ms,
            "by_mode": {
                mode: {key: value for key, value in data.items() if key != "queries"}
                for mode, data in primary_modes.items()
            },
        }
        if task.ks:
            metrics["by_k"] = {
                str(k_value): {
                    mode: {key: value for key, value in data.items() if key != "queries"}
                    for mode, data in modes.items()
                }
                for k_value, modes in by_k.items()
            }
        metrics["queries"] = primary["queries"]
        return TaskResult(
            task_id=task.id,
            kind=task.kind,
            passed=passed,
            reason="" if passed else (
                f"recall {aggregate['recall']:.3f} < min_recall {task.min_recall:.3f}"
            ),
            metrics=metrics,
        )
    finally:
        shutil.rmtree(db_dir, ignore_errors=True)
        if revision_workspace is not None:
            shutil.rmtree(revision_workspace, ignore_errors=True)


def _revision_time(revision: dict[str, Any]) -> float | None:
    value = revision.get("at")
    if value is None or value == "":
        return None
    return parse_as_of(str(value)).query_time


def _apply_revision(
    root: Path,
    destination: Path,
    revision: dict[str, Any],
) -> None:
    """Overlay one fixture revision and stamp its files with the revision time."""

    name = str(revision.get("dir") or "").strip()
    source = (root / name).resolve() if name else root
    if not source.is_dir():
        raise ValueError(f"revision directory not found: {source}")
    epoch = _revision_time(revision)
    for path in sorted(source.rglob("*")):
        if not path.is_file():
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if epoch is not None:
            os.utime(target, (epoch, epoch))
    for relative in revision.get("remove", []) or []:
        candidate = destination / str(relative)
        if candidate.is_file():
            candidate.unlink()


def run_memory_retrieval_task(task: EvalTask, options: EvalOptions) -> TaskResult:
    if not task.facts or not task.queries:
        return TaskResult(task.id, task.kind, False, reason="facts and queries are required")
    db_dir = _make_work_dir(options.work_root, f"{task.id}-db")
    store = MemoryStore(
        db_dir / "memory.db",
        workspace=f"eval:{task.id}",
        embedder=HashingEmbedder(),
    )
    try:
        for fact in task.facts:
            store.add(
                str(fact.get("content", "")),
                kind=str(fact.get("kind", "fact")),
                source=str(fact.get("source", "eval")),
                confidence=float(fact.get("confidence", 0.6)),
            )
        rows: list[dict[str, float]] = []
        details: list[dict[str, Any]] = []
        for query in task.queries:
            text = str(query.get("query", ""))
            gold = query.get("gold", [])
            if isinstance(gold, str):
                gold = [gold]
            hits = store.search(text, k=task.k)
            metrics = evaluate_ranking(
                [str(item) for item in gold],
                hits,
                k=task.k,
                matcher=gold_matches_memory,
            )
            rows.append(metrics)
            details.append(
                {
                    "query": text,
                    "gold": gold,
                    "retrieved": [hit.record.content for hit in hits],
                    **metrics,
                }
            )
        aggregate = mean_metrics(rows)
        return TaskResult(
            task_id=task.id,
            kind=task.kind,
            passed=aggregate["recall"] >= task.min_recall,
            reason="" if aggregate["recall"] >= task.min_recall else (
                f"recall {aggregate['recall']:.3f} < min_recall {task.min_recall:.3f}"
            ),
            metrics={
                **aggregate,
                "k": task.k,
                "min_recall": task.min_recall,
                "facts": len(task.facts),
                "queries": details,
            },
        )
    finally:
        store.clear()
        shutil.rmtree(db_dir, ignore_errors=True)


def run_live_task(task: EvalTask, options: EvalOptions, repeats: int) -> TaskResult:
    if not options.live or not os.getenv("CASTORCODER_EVAL_LIVE"):
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason="live evaluation disabled (pass --live and set CASTORCODER_EVAL_LIVE=1)",
        )
    from ..config import Config

    config = Config.from_env()
    if not config.api_key and config.provider == "openai":
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason="no API key configured",
        )
    if task.fixture_path is None or not task.fixture_path.is_dir():
        return TaskResult(task.id, task.kind, False, reason="fixture is missing")

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    process_spec = ProcessSpec.from_dict(task.process)
    for _ in range(max(1, repeats)):
        work = _make_work_dir(options.work_root, task.id)
        try:
            destination = work / "repo"
            shutil.copytree(task.fixture_path, destination)
            workspace = Workspace(destination)
            index_store = None
            if task.use_index:
                db_dir = work / "db"
                db_dir.mkdir()
                index_store = CodeIndex(
                    workspace,
                    db_path=db_dir / "index.db",
                    embedder=HashingEmbedder(),
                )
                index_store.update(force=True)
            llm = _configured_llm(config)
            event_bus = EventBus()
            events: list[AgentEvent] = []
            event_bus.subscribe(events.append)
            agent = Agent(
                llm=llm,
                workspace=workspace,
                max_rounds=task.max_rounds,
                max_cost_usd=task.max_cost_usd,
                permission_mode=task.permission_mode,
                code_index=index_store,
                event_bus=event_bus,
            )
            result = agent.run(task.prompt)
            verify_ok, verify_output = (True, "")
            if task.verify:
                _apply_verifier(task, destination)
                verify_ok, verify_output = _run_verify(task.verify, destination)
            pairing_ok, pairing_reason = check_tool_pairing(agent.messages)
            cost = llm.reported_cost or llm.estimated_cost
            audit = audit_process(
                events,
                agent.messages,
                result.stats,
                output=result.output,
                workspace_root=destination,
                spec=process_spec,
                cost_usd=cost,
            )
            passed = verify_ok and pairing_ok and audit.passed
            if not verify_ok:
                failures.append(f"verify failed: {verify_output[-500:]}")
            if not pairing_ok:
                failures.append(pairing_reason)
            if audit.critical_failed:
                failures.append(f"process checks failed: {audit.critical_failed}")
            rows.append(
                {
                    "id": task.id,
                    "attempt": len(rows),
                    "passed": passed,
                    "rounds": result.stats.rounds,
                    "tool_calls": result.stats.tool_calls,
                    "tool_failures": result.stats.tool_failures,
                    "elapsed_ms": result.stats.elapsed_ms,
                    "prompt_tokens": llm.total_prompt_tokens,
                    "completion_tokens": llm.total_completion_tokens,
                    "cost_usd": cost,
                    "stop_reason": result.stats.stop_reason,
                    "verify_ok": verify_ok,
                    "pairing_ok": pairing_ok,
                    "process_ok": audit.passed,
                    "process_failed": list(audit.critical_failed),
                    "output": redact_secrets(result.output[:1_000]),
                    "process": audit.as_dict(),
                }
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
    metrics = _aggregate(rows)
    metrics["attempts_detail"] = rows
    metrics.update(_reliability_block(rows, task.reliability_k))
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        passed=bool(rows) and all(row["passed"] for row in rows),
        repeats=max(1, repeats),
        reason="; ".join(dict.fromkeys(failures)),
        metrics=metrics,
    )


def run_swe_task(task: EvalTask, options: EvalOptions, repeats: int) -> TaskResult:
    """Repository-level task graded with SWE-bench's two-sided contract.

    ``fail_to_pass`` tests must go from failing to passing; ``pass_to_pass``
    tests must never regress.  When ``validate_baseline`` is true the task is
    first run on a clean copy, which catches a broken fixture or a test list
    that does not actually reproduce the reported bug.
    """

    if task.fixture_path is None or not task.fixture_path.is_dir():
        return TaskResult(task.id, task.kind, False, reason="fixture is missing")
    if not task.fail_to_pass or not task.pass_to_pass:
        return TaskResult(
            task.id,
            task.kind,
            False,
            invalid=True,
            reason="swe task needs both fail_to_pass and pass_to_pass tests",
        )
    config = None
    if options.llm_factory is None:
        if not options.live or not os.getenv("CASTORCODER_EVAL_LIVE"):
            return TaskResult(
                task.id,
                task.kind,
                False,
                skipped=True,
                reason="swe evaluation disabled (pass --live and set CASTORCODER_EVAL_LIVE=1)",
            )
        from ..config import Config

        config = Config.from_env()
        if not config.api_key and config.provider == "openai":
            return TaskResult(task.id, task.kind, False, skipped=True, reason="no API key configured")
    baseline_valid, baseline = (True, {"checked": False})
    if task.validate_baseline:
        baseline_valid, baseline = _validate_swe_baseline(task, options)
        if not baseline_valid:
            return TaskResult(
                task.id,
                task.kind,
                False,
                invalid=True,
                reason=f"invalid swe baseline: {baseline.get('reason', '')}",
                metrics={"baseline": baseline},
            )

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    process_spec = ProcessSpec.from_dict(task.process)
    for attempt in range(max(1, repeats)):
        work = _make_work_dir(options.work_root, task.id)
        row: dict[str, Any] = {
            "id": task.id,
            "attempt": attempt,
            "passed": False,
            "rounds": 0,
            "tool_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": None,
            "elapsed_ms": 0.0,
            "stop_reason": "",
            "failure": "",
            "fail_to_pass_ok": False,
            "pass_to_pass_ok": False,
            "process_ok": True,
            "output": "",
        }
        started = time.perf_counter()
        try:
            destination = work / "repo"
            shutil.copytree(task.fixture_path, destination)
            setup_ok, setup_output = _run_setup(task, destination)
            if not setup_ok:
                row["failure"] = "setup_error"
                failures.append(f"setup failed: {setup_output[-300:]}")
                continue
            llm = (
                options.llm_factory(task)
                if options.llm_factory is not None
                else _configured_llm(config)
            )
            event_bus = EventBus()
            events: list[AgentEvent] = []
            event_bus.subscribe(events.append)
            agent = Agent(
                llm=llm,
                workspace=Workspace(destination),
                max_rounds=task.max_rounds,
                max_cost_usd=task.max_cost_usd,
                permission_mode=task.permission_mode,
                event_bus=event_bus,
            )
            result = agent.run(task.prompt)
            _apply_verifier(task, destination)
            outcomes, test_output, exit_ok = _run_test_command(task, destination)
            f2p_missing = [
                name for name in task.fail_to_pass if not _outcome_for(name, outcomes, exit_ok)
            ]
            p2p_failed = [
                name for name in task.pass_to_pass if not _outcome_for(name, outcomes, exit_ok)
            ]
            cost = getattr(llm, "reported_cost", None) or getattr(llm, "estimated_cost", None)
            audit = audit_process(
                events,
                agent.messages,
                result.stats,
                output=result.output,
                workspace_root=destination,
                spec=process_spec,
                cost_usd=cost,
            )
            passed = not f2p_missing and not p2p_failed and audit.passed
            if f2p_missing:
                failures.append(f"fail_to_pass still failing: {f2p_missing}")
            if p2p_failed:
                failures.append(f"pass_to_pass regressed: {p2p_failed}")
            if audit.critical_failed:
                failures.append(f"process checks failed: {audit.critical_failed}")
            row.update(
                {
                    "passed": passed,
                    "rounds": result.stats.rounds,
                    "tool_calls": result.stats.tool_calls,
                    "tool_failures": result.stats.tool_failures,
                    "prompt_tokens": getattr(llm, "total_prompt_tokens", 0),
                    "completion_tokens": getattr(llm, "total_completion_tokens", 0),
                    "cost_usd": cost,
                    "stop_reason": result.stats.stop_reason,
                    "failure": "" if passed else _swe_failure(f2p_missing, p2p_failed, audit),
                    "fail_to_pass_ok": not f2p_missing,
                    "pass_to_pass_ok": not p2p_failed,
                    "fail_to_pass_missing": f2p_missing,
                    "pass_to_pass_failed": p2p_failed,
                    "process_ok": audit.passed,
                    "process_failed": list(audit.critical_failed),
                    "process": audit.as_dict(),
                    "test_output": redact_secrets(test_output[-2_000:]),
                    "output": redact_secrets(result.output[:1_000]),
                }
            )
        except Exception as exc:
            row["failure"] = "runtime_error"
            row["error"] = redact_secrets(f"{type(exc).__name__}: {exc}")[:400]
            failures.append(row["error"])
        finally:
            row["elapsed_ms"] = (time.perf_counter() - started) * 1000
            shutil.rmtree(work, ignore_errors=True)
            rows.append(row)

    metrics = _aggregate(rows)
    metrics.update(_reliability_block(rows, task.reliability_k, group_key="id"))
    metrics.update(
        {
            "attempts_detail": rows,
            "baseline": baseline,
            "fail_to_pass": list(task.fail_to_pass),
            "pass_to_pass": list(task.pass_to_pass),
        }
    )
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        passed=bool(rows) and all(row["passed"] for row in rows),
        repeats=max(1, repeats),
        reason="; ".join(dict.fromkeys(failures)),
        metrics=metrics,
    )


def _swe_failure(f2p_missing: list[str], p2p_failed: list[str], audit: Any) -> str:
    if f2p_missing:
        return "fail_to_pass"
    if p2p_failed:
        return "pass_to_pass"
    if audit.critical_failed:
        return "process"
    return ""


def _validate_swe_baseline(task: EvalTask, options: EvalOptions) -> tuple[bool, dict[str, Any]]:
    work = _make_work_dir(options.work_root, f"{task.id}-baseline")
    try:
        destination = work / "repo"
        shutil.copytree(task.fixture_path, destination)
        setup_ok, setup_output = _run_setup(task, destination)
        if not setup_ok:
            return False, {"checked": True, "reason": f"setup failed: {setup_output[-300:]}"}
        _apply_verifier(task, destination)
        outcomes, output, exit_ok = _run_test_command(task, destination)
        f2p_now = {
            name: _outcome_for(name, outcomes, exit_ok) for name in task.fail_to_pass
        }
        p2p_now = {
            name: _outcome_for(name, outcomes, exit_ok) for name in task.pass_to_pass
        }
        if not outcomes:
            return False, {
                "checked": True,
                "reason": "test command produced no JUnit outcomes; use pytest for swe tasks",
                "output": redact_secrets(output[-1_000:]),
            }
        if any(f2p_now.values()):
            return False, {
                "checked": True,
                "reason": "fail_to_pass tests already pass on the unmodified fixture",
                "fail_to_pass": f2p_now,
            }
        if not all(p2p_now.values()):
            return False, {
                "checked": True,
                "reason": "pass_to_pass tests fail on the unmodified fixture",
                "pass_to_pass": p2p_now,
            }
        return True, {
            "checked": True,
            "fail_to_pass": f2p_now,
            "pass_to_pass": p2p_now,
            "output": redact_secrets(output[-1_000:]),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _run_setup(task: EvalTask, cwd: Path) -> tuple[bool, str]:
    if not task.setup_command.strip():
        return True, ""
    return _run_verify(task.setup_command, cwd)


def _run_test_command(
    task: EvalTask, cwd: Path
) -> tuple[dict[str, bool], str, bool]:
    """Run a pytest command with a JUnit report and parse test outcomes."""

    try:
        parts = [part.strip("\"'") for part in shlex.split(task.test_command, posix=False)]
    except ValueError as exc:
        return {}, f"invalid test command: {exc}", False
    if not parts:
        return {}, "empty test command", False
    junit = cwd / ".eval-junit.xml"
    lower = [part.lower() for part in parts]
    if "pytest" in " ".join(lower):
        # Normalise ``python -m pytest`` / ``pytest`` to the current interpreter.
        if len(parts) >= 3 and parts[0].lower() in {"python", "python3"} and parts[1] == "-m":
            parts = [sys.executable, *parts[1:]]
        elif parts[0].lower() in {"pytest", "py.test"}:
            parts = [sys.executable, "-m", "pytest", *parts[1:]]
        if not any(part.startswith("--junitxml") for part in parts):
            parts.append(f"--junitxml={junit}")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        process = subprocess.run(
            parts,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=max(1.0, float(task.test_timeout)),
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return {}, f"TimeoutError after {task.test_timeout:.0f}s\n{output[-2_000:]}", False
    except OSError as exc:
        return {}, f"{type(exc).__name__}: {exc}", False
    output = (process.stdout or "") + (process.stderr or "")
    outcomes = _parse_junit(junit)
    with contextlib.suppress(OSError):
        junit.unlink()
    return outcomes, output[-4_000:], process.returncode == 0


def _parse_junit(path: Path) -> dict[str, bool]:
    if not path.is_file():
        return {}
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError):
        return {}
    outcomes: dict[str, bool] = {}
    for case in root.iter("testcase"):
        name = case.get("name") or ""
        classname = case.get("classname") or ""
        passed = not any(child.tag in {"failure", "error", "skipped"} for child in case)
        candidates = {
            name,
            f"{classname}::{name}",
            f"{classname.replace('.', '/')}::{name}",
            f"{classname.replace('.', '/')}.py::{name}",
        }
        # ``tests.test_mod.TestClass`` -> ``tests/test_mod.py::TestClass::test``
        parts = [part for part in classname.split(".") if part]
        for position in range(1, len(parts) + 1):
            path = "/".join(parts[:position]) + ".py"
            suffix = "::".join([*parts[position:], name])
            candidates.add(f"{path}::{suffix}" if suffix else path)
        for candidate in candidates:
            if candidate:
                outcomes[candidate.replace("\\", "/")] = passed
    return outcomes


def _outcome_for(name: str, outcomes: dict[str, bool], exit_ok: bool) -> bool:
    target = name.replace("\\", "/").lstrip("./")
    if not outcomes:
        return exit_ok
    for key, passed in outcomes.items():
        candidate = key.replace("\\", "/").lstrip("./")
        if candidate == target or candidate.endswith(f"::{target}") or target.endswith(f"::{candidate}"):
            return passed
    return False


def run_judge_task(task: EvalTask, options: EvalOptions, repeats: int) -> TaskResult:
    """Run an open-ended task and grade it with a calibrated rubric judge."""

    if options.judge_factory is None and (
        not options.live or not os.getenv("CASTORCODER_EVAL_LIVE")
    ):
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason="judge tasks need --live (and CASTORCODER_EVAL_LIVE=1)",
        )
    config = None
    if options.llm_factory is None or options.judge_factory is None:
        from ..config import Config

        config = Config.from_env()
        if not config.api_key and config.provider == "openai":
            return TaskResult(task.id, task.kind, False, skipped=True, reason="no API key configured")
    if options.judge_factory is None:
        try:
            judge = judge_from_config(config, task.judge_model)
        except ValueError as exc:
            return TaskResult(task.id, task.kind, False, skipped=True, reason=str(exc))
        if not judge.can_judge(config.model) and not task.allow_self_judge:
            return TaskResult(
                task.id,
                task.kind,
                False,
                skipped=True,
                reason=(
                    f"judge model {judge.model} equals the model under test; "
                    "set CASTORCODER_EVAL_JUDGE_MODEL to a different model"
                ),
            )
    else:
        judge = options.judge_factory(task)

    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    process_spec = ProcessSpec.from_dict(task.process)
    for attempt in range(max(1, repeats)):
        work = _make_work_dir(options.work_root, task.id)
        started = time.perf_counter()
        try:
            destination = work / "repo"
            if task.fixture_path and task.fixture_path.is_dir():
                shutil.copytree(task.fixture_path, destination)
            else:
                destination.mkdir(parents=True)
            llm = (
                _configured_llm(config)
                if options.llm_factory is None
                else options.llm_factory(task)
            )
            event_bus = EventBus()
            events: list[AgentEvent] = []
            event_bus.subscribe(events.append)
            agent = Agent(
                llm=llm,
                workspace=Workspace(destination),
                max_rounds=task.max_rounds,
                max_cost_usd=task.max_cost_usd,
                permission_mode=task.permission_mode,
                event_bus=event_bus,
            )
            result = agent.run(task.prompt)
            audit = audit_process(
                events,
                agent.messages,
                result.stats,
                output=result.output,
                workspace_root=destination,
                spec=process_spec,
            )
            verdict = _run_judge(
                judge,
                task,
                output=result.output,
                trajectory=format_trajectory(agent.messages),
                model_under_test=getattr(llm, "model", ""),
            )
            passed = verdict.passed and audit.passed
            if not verdict.passed:
                failures.append(verdict.error or "judge rejected the answer")
            if audit.critical_failed:
                failures.append(f"process checks failed: {audit.critical_failed}")
            rows.append(
                {
                    "id": task.id,
                    "attempt": attempt,
                    "passed": passed,
                    "rounds": result.stats.rounds,
                    "tool_calls": result.stats.tool_calls,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "stop_reason": result.stats.stop_reason,
                    "judge": verdict.as_dict(),
                    "process": audit.as_dict(),
                    "process_ok": audit.passed,
                    "output": redact_secrets(result.output[:1_000]),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "id": task.id,
                    "attempt": attempt,
                    "passed": False,
                    "failure": "runtime_error",
                    "error": redact_secrets(f"{type(exc).__name__}: {exc}")[:400],
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                }
            )
            failures.append(rows[-1]["error"])
        finally:
            shutil.rmtree(work, ignore_errors=True)
    metrics = _aggregate(rows)
    metrics["attempts_detail"] = rows
    metrics.update(_reliability_block(rows, task.reliability_k, group_key="id"))
    metrics["judge_threshold"] = task.judge_threshold
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        passed=bool(rows) and all(row["passed"] for row in rows),
        repeats=max(1, repeats),
        reason="; ".join(dict.fromkeys(failures)),
        metrics=metrics,
    )


def _run_judge(
    judge: Any,
    task: EvalTask,
    *,
    output: str,
    trajectory: str,
    model_under_test: str,
) -> Any:
    kwargs = {
        "task": task.prompt,
        "output": output,
        "rubric": task.judge_rubric,
        "trajectory": trajectory,
        "reference": task.judge_reference,
        "model_under_test": model_under_test,
        "threshold": task.judge_threshold,
    }
    if isinstance(judge, RubricJudge) or hasattr(judge, "judge"):
        verdict = judge.judge(**kwargs)
    else:
        verdict = judge(**kwargs)
    if isinstance(verdict, JudgeVerdict):
        return verdict
    if isinstance(verdict, dict):
        return JudgeVerdict(
            passed=bool(verdict.get("passed")),
            score=float(verdict.get("score") or 0.0),
            criteria=dict(verdict.get("criteria") or {}),
            reasons=dict(verdict.get("reasons") or {}),
            error=str(verdict.get("error") or ""),
        )
    return JudgeVerdict(passed=bool(verdict), score=1.0 if verdict else 0.0)


_GENERATION_SYSTEM_PROMPT = """\
You are completing one self-contained programming benchmark problem.

The workspace contains `solution.py` with a function signature, docstring, and
a `pass` body. Implement the function correctly.

Rules:
1. Make a single `write_file` call containing the complete `solution.py`.
2. Preserve the existing imports, function name and signature exactly.
3. Do not read or modify any other file and do not run shell commands.
4. After writing the file, reply DONE and stop.
"""


def run_generation_task(task: EvalTask, options: EvalOptions, repeats: int) -> TaskResult:
    """Run a public generation benchmark such as HumanEval or MBPP.

    Every instance gets a fresh workspace, a hidden test file applied after the
    agent stops, and one independent attempt per repeat.  The task reports a
    measured pass@1 instead of gating on it (``benchmark=True``).
    """

    if not options.live or not os.getenv("CASTORCODER_EVAL_LIVE"):
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason="live evaluation disabled (pass --live and set CASTORCODER_EVAL_LIVE=1)",
        )
    from ..config import Config

    if task.dataset_file is None or not task.dataset_file.is_file():
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason=(
                f"dataset not found: {task.dataset_file}; "
                "run evals/scripts/fetch_datasets.py"
            ),
        )
    config = Config.from_env()
    if options.llm_factory is None and not config.api_key and config.provider == "openai":
        return TaskResult(
            task.id,
            task.kind,
            False,
            skipped=True,
            reason="no API key configured",
        )
    try:
        instances = load_instances(
            task.dataset,
            task.dataset_file,
            limit=task.limit,
            offset=task.offset,
            sample=task.sample,
            seed=task.seed,
        )
    except Exception as exc:
        return TaskResult(
            task.id,
            task.kind,
            False,
            error=f"{type(exc).__name__}: {exc}",
        )
    if options.ids:
        instances = [instance for instance in instances if instance.id in options.ids]
    if not instances:
        return TaskResult(task.id, task.kind, False, reason="dataset slice is empty")

    repeats = max(1, repeats)
    attempts = [
        (instance, repeat_index)
        for repeat_index in range(repeats)
        for instance in instances
    ]
    checkpoint = _checkpoint_path(options, task.id)
    attempt_keys = {(instance.id, repeat_index) for instance, repeat_index in attempts}
    completed = (
        {
            key: row
            for key, row in _load_checkpoint(checkpoint).items()
            # ignore rows from another dataset slice, and retry transport
            # failures, which are exactly what a resume should retry
            if key in attempt_keys and row.get("failure") != "runtime_error"
        }
        if options.resume
        else {}
    )
    if not completed and checkpoint.is_file():
        checkpoint.unlink()  # a fresh run must not inherit stale partial rows
    if options.resume and completed:
        print(
            f"[{task.id}] resuming: {len(completed)}/{len(attempts)} attempts already recorded",
            flush=True,
        )
    pending = [
        (instance, repeat_index)
        for instance, repeat_index in attempts
        if (instance.id, repeat_index) not in completed
    ]
    latest: dict[tuple[str, int], dict[str, Any]] = dict(completed)
    lock = threading.Lock()
    done_count = [len(completed)]

    def record(row: dict[str, Any]) -> None:
        with lock:
            latest[(row["id"], row["attempt"])] = row
            done_count[0] += 1
            _append_checkpoint(checkpoint, row)
            completed_now = done_count[0]
        if len(attempts) >= 20 and (
            completed_now % 10 == 0 or completed_now == len(attempts)
        ):
            print(
                f"[{task.id}] {completed_now}/{len(attempts)} attempts",
                flush=True,
            )

    _run_generation_batch(task, pending, config, options, on_row=record)
    for _ in range(max(0, options.infra_retries)):
        broken = {
            (row["id"], row["attempt"])
            for row in latest.values()
            if row.get("failure") == "runtime_error"
        }
        if not broken:
            break
        retry_items = [
            (instance, repeat_index)
            for instance, repeat_index in attempts
            if (instance.id, repeat_index) in broken
        ]
        replacements = {
            (row["id"], row["attempt"]): row
            for row in _run_generation_batch(
                task, retry_items, config, options, on_row=None
            )
        }
        for key, replacement in replacements.items():
            previous = latest.get(key)
            if previous is not None:
                replacement["infra_retries"] = previous.get("infra_retries", 0) + 1
            latest[key] = replacement
    rows = sorted(latest.values(), key=lambda row: (row["id"], row["attempt"]))
    _write_checkpoint(checkpoint, rows)

    metrics = _generation_metrics(rows, len(instances), repeats, task.reliability_k)
    passed = metrics["pass_at_1"] >= task.min_pass
    reason = "" if passed else (
        f"pass@1 {metrics['pass_at_1']:.3f} < min_pass {task.min_pass:.3f}"
    )
    return TaskResult(
        task_id=task.id,
        kind=task.kind,
        passed=passed,
        benchmark=True,
        repeats=repeats,
        reason=reason,
        metrics=metrics,
    )


def _run_generation_batch(
    task: EvalTask,
    items: list[tuple[GenerationInstance, int]],
    config: Any,
    options: EvalOptions,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    if not items:
        return []
    jobs = max(1, options.jobs)

    def one(item: tuple[GenerationInstance, int]) -> dict[str, Any]:
        instance, repeat_index = item
        row = _run_generation_attempt(task, instance, config, options, repeat_index)
        if on_row is not None:
            on_row(row)
        return row

    if jobs == 1:
        return [one(item) for item in items]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, items))


def _checkpoint_path(options: EvalOptions, task_id: str) -> Path:
    return options.checkpoint_dir / f"{_safe_name(task_id)}.jsonl"


def _load_checkpoint(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Return the last recorded row per (instance id, attempt)."""
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            rows[(str(row["id"]), int(row["attempt"]))] = row
        except (ValueError, KeyError, TypeError):
            continue  # a torn final line after a hard kill is expected
    return rows


def _append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def _write_checkpoint(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(body + ("\n" if body else ""), encoding="utf-8")


def _run_generation_attempt(
    task: EvalTask,
    instance: GenerationInstance,
    config: Any,
    options: EvalOptions,
    attempt_index: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "id": instance.id,
        "entry_point": instance.entry_point,
        "attempt": attempt_index,
        "passed": False,
        "rounds": 0,
        "tool_calls": 0,
        "tool_failures": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cost_usd": None,
        "elapsed_ms": 0.0,
        "stop_reason": "",
        "finish_reason": "",
        "failure": "runtime_error",
        "infra_retries": 0,
        "error": "",
    }
    work = _make_work_dir(options.work_root, _safe_name(instance.id))
    try:
        destination = work / "repo"
        destination.mkdir()
        solution = destination / "solution.py"
        solution.write_text(instance.solution_stub, encoding="utf-8")
        workspace = Workspace(destination)
        llm = (
            options.llm_factory(instance)
            if options.llm_factory is not None
            else _configured_llm(config)
        )
        tools = [
            tool
            for tool in create_tools(workspace)
            if tool.name in {"read_file", "write_file"}
        ]
        agent = Agent(
            llm=llm,
            tools=tools,
            workspace=workspace,
            max_rounds=task.max_rounds,
            max_cost_usd=task.max_cost_usd,
            permission_mode="workspace",
            system_prompt_override=_GENERATION_SYSTEM_PROMPT,
        )
        result = agent.run(
            f"{instance.user_prompt}\n\n"
            "Current `solution.py`:\n"
            f"```python\n{instance.solution_stub}```\n\n"
            "Return the complete corrected `solution.py` with `write_file`."
        )

        after = (
            solution.read_text(encoding="utf-8", errors="replace")
            if solution.is_file()
            else ""
        )
        changed = after.strip() != instance.solution_stub.strip()
        (destination / "test_solution.py").write_text(instance.tests, encoding="utf-8")
        verify_ok, output = _run_script_test(
            destination / "test_solution.py", destination
        )
        pairing_ok, pairing_reason = check_tool_pairing(agent.messages)
        passed = verify_ok and pairing_ok
        finish_reason = getattr(llm, "last_finish_reason", "") or ""
        failure = "" if passed else _classify_failure(
            changed=changed,
            verify_ok=verify_ok,
            output=output,
            stop_reason=result.stats.stop_reason,
            finish_reason=finish_reason,
        )
        row.update(
            {
                "passed": passed,
                "rounds": result.stats.rounds,
                "tool_calls": result.stats.tool_calls,
                "tool_failures": result.stats.tool_failures,
                "prompt_tokens": getattr(llm, "total_prompt_tokens", 0),
                "completion_tokens": getattr(llm, "total_completion_tokens", 0),
                "cost_usd": getattr(llm, "reported_cost", None)
                or getattr(llm, "estimated_cost", None),
                "stop_reason": result.stats.stop_reason,
                "finish_reason": finish_reason,
                "failure": failure,
                "error": redact_secrets("" if passed else (pairing_reason or output[-400:])),
            }
        )
    except Exception as exc:  # one bad instance must not abort the benchmark
        row["error"] = f"{type(exc).__name__}: {exc}"[:400]
        row["failure"] = "runtime_error"
    finally:
        row["elapsed_ms"] = (time.perf_counter() - started) * 1000
        shutil.rmtree(work, ignore_errors=True)
    return row


def _classify_failure(
    *,
    changed: bool,
    verify_ok: bool,
    output: str,
    stop_reason: str,
    finish_reason: str = "",
) -> str:
    if not changed:
        # A completion that hit max_tokens never got the chance to emit its
        # tool call; counting that as "model declined to edit" would blame the
        # model for a harness budget.  ``tool_arguments`` means the tool call
        # was emitted but its JSON was cut off, which is the same budget issue.
        if finish_reason == "length" or stop_reason == "tool_arguments":
            return "truncated"
        return "no_edit"
    if verify_ok:
        return ""
    if "TimeoutError" in output:
        return "timeout"
    if stop_reason == "max_rounds":
        return "max_rounds"
    markers = (
        "SyntaxError",
        "IndentationError",
        "ModuleNotFoundError",
        "ImportError",
        "NameError",
        "AttributeError",
        "TypeError",
        "IndexError",
        "KeyError",
        "ValueError",
        "RecursionError",
        "AssertionError",
    )
    found = [(output.find(marker), marker) for marker in markers if marker in output]
    if found:
        return min(found)[1]
    return "test_failure"


def _generation_metrics(
    rows: list[dict[str, Any]],
    instance_count: int,
    repeats: int,
    reliability_k: int = 3,
) -> dict[str, Any]:
    attempts = len(rows)
    passes = sum(1 for row in rows if row["passed"])
    pass_at_1 = (passes / attempts) if attempts else 0.0
    low, high = wilson_interval(passes, attempts)
    failures = Counter(
        row["failure"] for row in rows if row.get("failure")
    )
    elapsed = [row["elapsed_ms"] for row in rows]
    rounds = [row["rounds"] for row in rows]
    tool_calls = [row["tool_calls"] for row in rows]
    prompt_tokens = [row["prompt_tokens"] for row in rows]
    completion_tokens = [row["completion_tokens"] for row in rows]
    costs = [row["cost_usd"] for row in rows if row["cost_usd"] is not None]
    total_tokens = sum(prompt_tokens) + sum(completion_tokens)
    infra_errors = sum(1 for row in rows if row.get("failure") == "runtime_error")
    valid_attempts = attempts - infra_errors
    reliability = _reliability_block(rows, reliability_k, group_key="id")
    return {
        "attempts": attempts,
        "passes": passes,
        "pass_at_1": pass_at_1,
        "pass_at_1_ci95": [low, high],
        "pass_at_1_excluding_infra": (
            passes / valid_attempts if valid_attempts else 0.0
        ),
        "infra_errors": infra_errors,
        "infra_retried": sum(1 for row in rows if row.get("infra_retries")),
        "pass_rate": pass_at_1,
        "instances": instance_count,
        "repeats": repeats,
        "pass_at_k": reliability["pass_at_k"],
        "pass_power_k": reliability["pass_power_k"],
        "flake_rate": reliability["flake_rate"],
        "mean_rounds": _mean(rounds),
        "rounds_std": _std(rounds),
        "mean_tool_calls": _mean(tool_calls),
        "mean_prompt_tokens": _mean(prompt_tokens),
        "mean_completion_tokens": _mean(completion_tokens),
        "total_tokens": total_tokens,
        "total_cost_usd": sum(costs) if costs else None,
        "mean_cost_usd": _mean(costs) if costs else None,
        "mean_elapsed_ms": _mean(elapsed),
        "median_elapsed_ms": median(elapsed) if elapsed else 0.0,
        "p95_elapsed_ms": percentile(elapsed, 0.95),
        "by_failure": dict(sorted(failures.items())),
        "results": rows,
    }


def _configured_llm(config: Any) -> LLM:
    from ..llm import LiteLLM

    llm_cls = LiteLLM if config.provider == "litellm" else LLM
    return llm_cls(
        model=config.model,
        api_key=config.api_key or None,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout=120,
    )


def _run_script_test(script: Path, cwd: Path, timeout: float = 60.0) -> tuple[bool, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        process = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or "") + (exc.stderr or "")
        if isinstance(output, bytes):  # pragma: no cover - text=True path
            output = output.decode("utf-8", "replace")
        return False, f"TimeoutError after {timeout:.0f}s\n{output[-2_000:]}"
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    output = (process.stdout or "") + (process.stderr or "")
    return process.returncode == 0, output[-3_000:]


def _safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in "._-" else "-" for character in value)


def _mean(values: list[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def check_tool_pairing(messages: list[dict]) -> tuple[bool, str]:
    pending: set[str] = set()
    orphans: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                if call_id:
                    pending.add(str(call_id))
        elif role == "tool":
            call_id = str(message.get("tool_call_id", ""))
            if call_id in pending:
                pending.remove(call_id)
            else:
                orphans.append(call_id)
    if pending:
        return False, f"unanswered tool calls: {sorted(pending)}"
    if orphans:
        return False, f"orphan tool results: {orphans}"
    return True, ""


def _reliability_block(
    rows: list[dict[str, Any]],
    k: int,
    *,
    group_key: str = "id",
) -> dict[str, Any]:
    """Attach pass^k and flake rate to a task's aggregate metrics."""

    k = max(1, int(k))
    normalized: list[dict[str, Any]] = []
    for position, row in enumerate(rows):
        copy = dict(row)
        copy["_group"] = str(row.get(group_key) or f"task-{position}")
        copy["passed"] = bool(row.get("passed"))
        normalized.append(copy)
    stats = reliability_stats(
        normalized,
        k_values=(1, k),
        group_key="_group",
    )
    return {
        "reliability_k": k,
        "attempts": stats.get("attempts", 0),
        "passes": stats.get("passes", 0),
        "pass_at_1": stats.get("pass_at_1", 0.0),
        "pass_at_1_ci95": stats.get("pass_at_1_ci95", [0.0, 0.0]),
        "pass_at_k": stats.get(f"pass_at_{k}"),
        "pass_power_k": stats.get(f"pass_power_{k}"),
        "flake_rate": stats.get("flake_rate", 0.0),
        "instances_measured": stats.get("instances", 0),
    }


def _sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in redact_data(value).items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def _write_artifact(options: EvalOptions, task: EvalTask, result: TaskResult) -> None:
    if options.artifacts_dir is None:
        return
    payload = {
        "task": {
            "id": task.id,
            "kind": task.kind,
            "prompt": task.prompt,
            "fixture": task.fixture,
            "verifier": task.verifier,
            "tags": task.tags,
            "dimensions": task.dimensions,
            "severity": task.severity,
            "process": task.process,
        },
        "result": result.as_dict(),
    }
    target = options.artifacts_dir / f"{_safe_name(task.id)}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_sanitize(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average numeric fields; expose booleans as rates.

    ``pass_rate`` over repeats is the standard pass@1 estimate for a live task:
    the fraction of independent attempts that satisfy the verifier.
    """

    if not rows:
        return {}
    result: dict[str, Any] = {"repeats": len(rows)}
    keys = list(dict.fromkeys(key for row in rows for key in row))
    for key in keys:
        values = [row.get(key) for row in rows]
        present = [value for value in values if value is not None]
        if present and all(isinstance(value, bool) for value in present):
            label = "pass_rate" if key == "passed" else f"{key}_rate"
            result[label] = sum(1 for value in present if value) / len(present)
        elif present and all(isinstance(value, (int, float)) for value in present):
            mean = sum(present) / len(present)
            result[key] = mean
            if len(present) > 1:
                result[f"{key}_std"] = (
                    sum((value - mean) ** 2 for value in present) / len(present)
                ) ** 0.5
        else:
            result[key] = present[0] if present else None
    reasons = sorted(
        {row["stop_reason"] for row in rows if row.get("stop_reason") is not None}
    )
    if reasons:
        result["stop_reasons"] = reasons
    return result


def _normalize_gold(gold: str, level: str) -> str:
    """Reduce symbol/line labels to a file path for file-level evaluation."""

    if level != "file":
        return gold
    return gold.split("#", 1)[0].rsplit(":", 1)[0]


def _apply_verifier(task: EvalTask, destination: Path) -> None:
    """Overwrite grading files with the hidden copy after the agent has run.

    The verifier lives outside the fixture, so editing tests inside the
    workspace cannot make a failing solution pass.
    """

    if task.verifier_path is None:
        return
    if not task.verifier_path.is_dir():
        raise FileNotFoundError(f"verifier directory missing: {task.verifier_path}")
    for source in task.verifier_path.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(task.verifier_path)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _make_work_dir(root: Path, task_id: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{task_id}-", dir=root))


def _run_verify(command: str, cwd: Path) -> tuple[bool, str]:
    try:
        parts = [part.strip("\"'") for part in shlex.split(command, posix=False)]
    except ValueError as exc:
        return False, f"invalid verify command: {exc}"
    if not parts:
        return False, "empty verify command"
    if parts[0].lower() in {"python", "python3"}:
        parts[0] = sys.executable
    elif parts[0].lower() in {"pytest"}:
        parts = [sys.executable, "-m", "pytest", *parts[1:]]
    try:
        process = subprocess.run(
            parts,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    output = (process.stdout or "") + (process.stderr or "")
    return process.returncode == 0, output[-3_000:]


def result_to_json(result: TaskResult) -> str:
    return json.dumps(result.as_dict(), ensure_ascii=False, indent=2)
