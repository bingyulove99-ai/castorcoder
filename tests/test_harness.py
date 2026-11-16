"""Super-agent harness: work stages, autonomy, persistence and jobs."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from castorcoder.agent import Agent
from castorcoder.config import Config
from castorcoder.evals.runner import ScriptedLLM
from castorcoder.harness.board import WorkBoard
from castorcoder.harness.health import load_health_snapshot
from castorcoder.harness.jobs import BackgroundJobManager
from castorcoder.harness.models import item_stage, needs_person
from castorcoder.harness.outbox import NotificationOutbox
from castorcoder.harness.policy import HarnessPolicy
from castorcoder.harness.rules import AutonomyRule
from castorcoder.harness.store import FileLock
from castorcoder.harness.tools import BackgroundJobTool, WorkerReportTool, WorkItemTool
from castorcoder.harness.worktree import WorktreeManager
from castorcoder.llm import LLMResponse, ToolCall


def test_work_item_stage_follows_reports_and_attention(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Ship parser", scope="edit", policy_version="p1")
    assert item_stage(board.get(item["id"])) == "queued"

    board.report(item["id"], "progress", "reading the parser")
    assert item_stage(board.get(item["id"])) == "working"

    board.ask(item["id"], "Keep backwards compatibility?", ["yes", "no"])
    assert item_stage(board.get(item["id"])) == "awaiting_answer"
    assert needs_person(board.get(item["id"]))

    board.answer(item["id"], "yes")
    assert item_stage(board.get(item["id"])) == "working"

    board.report(item["id"], "ready", "implemented and verified", tests="pytest -q")
    assert item_stage(board.get(item["id"])) == "awaiting_review"

    board.report(item["id"], "blocked", "needs a credential")
    assert item_stage(board.get(item["id"])) == "blocked"

    board.report(item["id"], "completed", "done")
    assert item_stage(board.get(item["id"])) == "done"


def test_work_board_persists_and_renders(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Add cache", objective="memoize lookups", scope="edit")
    board.report(item["id"], "progress", "halfway")
    board.ask(item["id"], "Which cache backend?")

    reloaded = WorkBoard(tmp_path)
    loaded = reloaded.get(item["id"])
    assert loaded is not None
    assert loaded["attention"]["question"] == "Which cache backend?"
    assert item_stage(loaded) == "awaiting_answer"
    assert "W1" in reloaded.render()
    assert reloaded.summary()["needs_person"] == 1


def test_autonomy_policy_controls_inferred_work(tmp_path):
    from castorcoder.harness.rules import AutonomyRule

    rule = AutonomyRule(
        id="cleanup",
        title="Routine cleanup",
        instruction="Remove dead code found during normal work",
        scope="edit",
        keywords=("cleanup",),
    )
    board = WorkBoard(tmp_path)
    observe = WorkItemTool(
        board, HarnessPolicy(mode="observe", rules=(rule,))
    )
    output = observe.execute("create", title="Proactive cleanup", strength="inferred")
    assert "observed" in output
    assert board.get(1)["status"] == "proposed"
    assert item_stage(board.accept(1)) == "queued"

    off = WorkItemTool(board, HarnessPolicy(mode="off", rules=(rule,)))
    refused = off.execute("create", title="Another cleanup", strength="inferred")
    assert "Refused" in refused
    assert board.get(2) is None

    auto = WorkItemTool(board, HarnessPolicy(mode="auto", rules=(rule,)))
    created = auto.execute("create", title="Accepted cleanup", strength="inferred")
    assert "open" in created
    assert board.get(2)["status"] == "open"


def test_work_item_ask_uses_callback_and_records_answer(tmp_path):
    board = WorkBoard(tmp_path)
    board.create("Decide API shape", scope="edit")
    tool = WorkItemTool(
        board,
        HarnessPolicy(),
        ask_callback=lambda question, options: "use JSON",
    )
    output = tool.execute("ask", work_id=1, question="JSON or TOML?", options=["JSON", "TOML"])
    assert "User answered: use JSON" in output
    attention = board.get(1)["attention"]
    assert attention["status"] == "answered"
    assert attention["answer"] == "use JSON"


def test_work_item_ask_without_callback_stays_pending(tmp_path):
    board = WorkBoard(tmp_path)
    board.create("Decide API shape", scope="edit")
    tool = WorkItemTool(board, HarnessPolicy())
    output = tool.execute("ask", work_id=1, question="JSON or TOML?")
    assert "awaiting_answer" in output
    assert "/work answer 1" in output
    assert board.get(1)["attention"]["status"] == "pending"


def test_background_job_records_output_and_drains_once(tmp_path):
    manager = BackgroundJobManager(tmp_path)
    job = manager.start(
        "print a marker",
        argv=[sys.executable, "-c", "print('job-marker-42')"],
        encoding="utf-8",
    )
    finished = manager.wait(job.id, timeout=20)
    assert finished is not None
    assert finished.status == "completed"
    assert finished.exit_code == 0
    assert "job-marker-42" in manager.output(job.id)

    drained = manager.drain_completed()
    assert [item["id"] for item in drained] == [job.id]
    assert "job-marker-42" in drained[0]["output_tail"]
    assert manager.drain_completed() == []


def test_background_jobs_loaded_after_restart_are_interrupted(tmp_path):
    root = tmp_path / ".castorcoder" / "superagent" / "jobs"
    root.mkdir(parents=True)
    (root / "jobs.json").write_text(json.dumps({
        "version": 1,
        "next_id": 2,
        "jobs": [{
            "id": "job-1",
            "command": "sleep 100",
            "status": "running",
            "pid": 999_999,
            "started_at": "2026-01-01T00:00:00",
        }],
    }), encoding="utf-8")

    manager = BackgroundJobManager(tmp_path)
    job = manager.get("job-1")
    assert job is not None
    assert job.status == "interrupted"


def test_background_job_tool_starts_and_reports(tmp_path):
    manager = BackgroundJobManager(tmp_path)

    class Shell:
        @staticmethod
        def _shell_for(command):
            return [sys.executable, "-c", "print('tool-marker')"], False, "utf-8"

    tool = BackgroundJobTool(manager, Shell())
    output = tool.execute("start", command="ignored")
    assert "Started background job job-1" in output
    listed = tool.execute("list")
    assert "job-1" in listed
    manager.wait("job-1", timeout=20)
    assert "tool-marker" in tool.execute("output", job_id="job-1")


def test_agent_injects_harness_context_and_recovery(tmp_path):
    agent = Agent(ScriptedLLM([LLMResponse(content="ok")]), workspace=tmp_path, superagent=True)
    assert agent.work_board is not None
    assert agent.job_manager is not None
    names = {tool.name for tool in agent.tools}
    assert {"work_item", "background_job"} <= names

    item = agent.work_board.create("Inspect repository", scope="read")
    agent.work_board.report(item["id"], "progress", "inspecting")
    section = agent._harness_section()
    assert "SuperAgent harness" in section
    assert "W1" in section
    assert "Harness discipline" in section

    assert agent.prepare_recovery("test resume") == 1
    agent._collect_harness_notice("test-run")
    assert "restarted" in agent._harness_section()
    assert agent.work_board.get(1)["interrupted"]


def test_agent_delivers_completed_job_at_the_next_run(tmp_path):
    agent = Agent(ScriptedLLM([]), workspace=tmp_path, superagent=True)
    job = agent.job_manager.start(
        "marker",
        argv=[sys.executable, "-c", "print('wake-marker')"],
        encoding="utf-8",
    )
    agent.job_manager.wait(job.id, timeout=20)
    agent._collect_harness_notice("run-1")
    section = agent._harness_section()
    assert job.id in section
    assert "wake-marker" in section


def test_config_parses_harness_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("CASTORCODER_AUTONOMY", "observe")
    monkeypatch.setenv("CASTORCODER_AUTONOMY_SCOPE", "read")
    monkeypatch.setenv("CASTORCODER_BACKGROUND_JOBS", "0")
    config = Config.from_env(config_path=tmp_path / "missing.toml", workspace=tmp_path)
    assert config.superagent is True
    assert config.autonomy_mode == "observe"
    assert config.autonomy_scope == "read"
    assert config.background_jobs is False

    bad = Config(autonomy_mode="sometimes")
    with pytest.raises(ValueError):
        bad.validate()


def test_work_board_validation_and_limits(tmp_path):
    board = WorkBoard(tmp_path, max_open=1)
    with pytest.raises(ValueError):
        board.create("   ")
    item = board.create("One", scope="edit")
    with pytest.raises(ValueError):
        board.create("Two", scope="edit")
    with pytest.raises(ValueError):
        board.report(99, "progress", "missing")
    with pytest.raises(ValueError):
        board.report(item["id"], "bogus", "bad kind")
    with pytest.raises(ValueError):
        board.answer(item["id"], "nothing pending")
    board.ask(item["id"], "First question?")
    with pytest.raises(ValueError):
        board.ask(item["id"], "Second question?")
    with pytest.raises(ValueError):
        board.accept(item["id"])
    board.stop(item["id"], "cancelled")
    assert item_stage(board.get(item["id"])) == "stopped"
    assert board.open_items() == []


def test_work_board_tolerates_corrupt_files(tmp_path):
    path = tmp_path / ".castorcoder" / "superagent" / "work.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    board = WorkBoard(tmp_path)
    assert board.snapshot() == []
    item = board.create("Recovered")
    assert item["id"] == 1

    path.write_text(json.dumps({"next_id": 3, "items": [
        {"id": 1}, {"id": 2, "title": "Valid"}, "junk",
    ]}), encoding="utf-8")
    board = WorkBoard(tmp_path)
    assert [item["id"] for item in board.snapshot()] == [2]
    assert board.create("Next")["id"] == 3


def test_proposed_work_cannot_be_reported_before_accept(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Proposal", proposed=True, strength="inferred")
    assert item_stage(board.get(item["id"])) == "observed"
    with pytest.raises(ValueError):
        board.report(item["id"], "progress", "starting anyway")
    board.accept(item["id"])
    board.report(item["id"], "progress", "accepted")
    assert item_stage(board.get(item["id"])) == "working"


def test_work_item_tool_covers_report_show_complete_and_errors(tmp_path):
    board = WorkBoard(tmp_path)
    tool = WorkItemTool(board, HarnessPolicy())
    assert tool.execute("report", kind="progress", summary="x").startswith("Error")

    item = board.create("Implement cache", scope="edit")
    assert "W1" in tool.execute("report", work_id=item["id"], kind="progress", summary="half")
    assert "Implement cache" in tool.execute("show", work_id=item["id"])
    assert "W1" in tool.execute("list")
    assert tool.execute("complete", work_id=item["id"], outcome="done") .startswith("Work item W1 completed")
    assert board.get(item["id"])["status"] == "done"
    assert tool.execute("bogus").startswith("Error: unknown action")
    assert tool.execute("ask", work_id=item["id"], question="") .startswith("Error")
    assert tool.execute("answer", work_id=item["id"], answer="") .startswith("Error")


def test_background_job_manager_limits_and_errors(tmp_path):
    manager = BackgroundJobManager(tmp_path, max_running=1)
    job = manager.start(
        "sleep",
        argv=[sys.executable, "-c", "import time; time.sleep(5)"],
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        manager.start("another", argv=[sys.executable, "-c", "print(1)"])
    assert manager.get("missing") is None
    assert "unknown" in manager.output("missing")
    assert manager.wait("missing") is None
    assert manager.kill("missing") is None
    killed = manager.kill(job.id)
    assert killed is not None and killed.status == "killed"
    assert manager.list(limit=1)


def test_background_job_tool_error_paths(tmp_path):
    manager = BackgroundJobManager(tmp_path)

    class Shell:
        @staticmethod
        def _shell_for(command):
            return [sys.executable, "-c", "import time; time.sleep(5)"], False, "utf-8"

    tool = BackgroundJobTool(manager, Shell(), wait_limit=1)
    assert tool.execute("start", command="").startswith("Error")
    assert "Blocked" in tool.execute("start", command="rm -rf /")
    assert tool.execute("status", job_id="missing").startswith("Error")
    assert tool.execute("output", job_id="missing").startswith("Error")
    assert tool.execute("kill", job_id="missing").startswith("Error")
    started = tool.execute("start", command="sleep")
    assert "Started background job job-1" in started
    waiting = tool.execute("wait", job_id="job-1", timeout=99)
    assert "still running" in waiting
    assert tool.execute("kill", job_id="job-1").startswith("job-1")


def test_inferred_work_requires_an_enabled_matching_rule(tmp_path):
    board = WorkBoard(tmp_path)
    auto = WorkItemTool(board, HarnessPolicy(mode="auto"))
    refused = auto.execute("create", title="Proactive cleanup", strength="inferred")
    assert "Refused" in refused
    assert board.get(1) is None

    unrelated = AutonomyRule(
        id="docs",
        title="Documentation",
        instruction="Update docs",
        scope="read",
        keywords=("docs",),
    )
    tool = WorkItemTool(board, HarnessPolicy(mode="auto", rules=(unrelated,)))
    ignored = tool.execute(
        "create", title="Proactive cleanup", strength="inferred"
    )
    assert "Ignored" in ignored or "Refused" in ignored
    assert board.get(1) is None

    wrong_scope = tool.execute(
        "create",
        title="Update docs",
        strength="inferred",
        scope="execute",
    )
    assert "does not cover" in wrong_scope or "Refused" in wrong_scope


def test_work_board_revalidates_and_revokes_inferred_mandates(tmp_path):
    rule = AutonomyRule(
        id="cleanup", title="Cleanup", instruction="Clean up", keywords=("cleanup",)
    )
    board = WorkBoard(tmp_path)
    item = board.create(
        "Proactive cleanup",
        scope="edit",
        strength="inferred",
        rules=["cleanup"],
    )
    assert board.revalidate(HarnessPolicy(mode="auto", rules=(rule,))) == []
    revoked = board.revalidate(HarnessPolicy(mode="observe", rules=(rule,)))
    assert [entry["id"] for entry in revoked] == [item["id"]]
    loaded = board.get(item["id"])
    assert loaded["status"] == "stopped"
    assert loaded["mandate_status"] == "revoked"
    assert item_stage(loaded) == "stopped"


def test_work_board_assignment_lifecycle_and_stage(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Ship parser", scope="edit")
    assignment = board.start_assignment(
        item["id"], executor="worker", workspace=str(tmp_path), branch="castorcoder/W1"
    )
    assert assignment["status"] == "running"
    assert item_stage(board.get(item["id"])) == "working"
    ended = board.end_assignment(item["id"], assignment["id"], result="done")
    assert ended["status"] == "ended"
    assert item_stage(board.get(item["id"])) == "queued"


def test_worker_report_tool_updates_the_assigned_item(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Ship parser", scope="edit")
    tool = WorkerReportTool(board, item["id"])
    assert "reported progress" in tool.execute(
        "report", kind="progress", summary="reading code"
    )
    assert item_stage(board.get(item["id"])) == "working"
    assert "awaiting_answer" in tool.execute("ask", question="Which API?")
    assert "Ship parser" in tool.execute("status")


def test_notification_outbox_claims_and_acknowledges_once(tmp_path):
    outbox = NotificationOutbox(tmp_path)
    first = outbox.enqueue("job.completed", {"summary": "job-1"}, key="job:job-1")
    duplicate = outbox.enqueue("job.completed", {"summary": "job-1"}, key="job:job-1")
    assert first["id"] == duplicate["id"]
    claimed = outbox.claim(limit=10)
    assert [item["id"] for item in claimed] == [first["id"]]
    assert outbox.pending() == []
    assert outbox.ack([first["id"]]) == 1
    assert outbox.summary()["delivered"] == 1

    recovery = outbox.enqueue("recovery", {"note": "resumed"}, key="recovery:1")
    claimed = outbox.claim(limit=10)
    assert claimed[0]["id"] == recovery["id"]
    assert outbox.release([recovery["id"]], error="model call failed") == 1
    assert outbox.summary()["pending"] == 1
    claimed = outbox.claim(limit=10)
    assert claimed[0]["id"] == recovery["id"]
    assert outbox.release([recovery["id"]], error="again") == 1
    assert outbox.summary()["pending"] == 1


def test_file_lock_is_reentrant(tmp_path):
    lock = FileLock(tmp_path / ".castorcoder" / "superagent" / "test.lock")
    with lock, lock:
        assert True
    assert lock._depth == 0


def test_worktree_manager_falls_back_without_git(tmp_path, monkeypatch):
    manager = WorktreeManager(tmp_path)
    monkeypatch.setattr(manager, "is_git", lambda: False)
    info = manager.create(1, "Ship parser")
    assert info["kind"] == "shared"
    assert "not a Git repository" in info["error"]
    assert manager.remove(1) == {
        "path": str(tmp_path / ".castorcoder" / "superagent" / "worktrees" / "W1"),
        "removed": False,
        "error": "",
    }
    disabled = WorktreeManager(tmp_path, enabled=False)
    assert disabled.create(1, "Ship parser")["kind"] == "shared"


def test_worktree_manager_creates_and_removes_a_git_worktree(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "app.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=test@example.com", "-c", "user.name=Test",
         "commit", "-m", "init"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    manager = WorktreeManager(tmp_path)
    info = manager.create(1, "Ship parser")
    assert info["kind"] == "worktree"
    assert info["error"] == ""
    worktree = tmp_path / ".castorcoder" / "superagent" / "worktrees" / "W1"
    assert worktree.is_dir()
    assert (worktree / "app.py").is_file()
    assert info["branch"].startswith("castorcoder/W1-")
    assert manager.remove(1)["removed"] is True


def test_agent_dispatch_runs_a_worker_and_records_the_assignment(tmp_path):
    agent = Agent(
        ScriptedLLM([LLMResponse(content="worker finished the job")]),
        workspace=tmp_path,
        superagent=True,
        isolate_work=False,
        background_jobs=False,
    )
    item = agent.work_board.create("Ship parser", objective="parse config", scope="edit")
    result = agent._dispatch_work_item(item["id"])
    assert "Dispatched W1" in result
    loaded = agent.work_board.get(item["id"])
    assert loaded["assignments"][-1]["status"] == "ended"
    assert any(report["kind"] == "progress" for report in loaded["reports"])
    assert "worker finished" in loaded["reports"][-1]["summary"] or "worker finished" in loaded["reports"][-1]["details"]


def test_health_snapshot_reports_actionable_checks(tmp_path):
    board = WorkBoard(tmp_path)
    item = board.create("Ship parser", scope="edit")
    board.report(item["id"], "ready", "implemented", tests="pytest -q")
    snapshot = load_health_snapshot(tmp_path, autonomy_mode="auto", enabled_rules=0)
    names = {check["name"] for check in snapshot["checks"]}
    assert {"work-board", "background-jobs", "outbox", "ledger", "autonomy"} <= names
    assert snapshot["status"] in {"attention", "ok"}
    autonomy = next(check for check in snapshot["checks"] if check["name"] == "autonomy")
    assert autonomy["status"] == "attention"


def test_active_mandate_scope_blocks_tools_at_the_boundary(tmp_path):
    agent = Agent(
        ScriptedLLM([]),
        workspace=tmp_path,
        superagent=True,
        background_jobs=False,
        isolate_work=False,
    )
    item = agent.work_board.create("Read only", scope="read")
    agent._activate_work_item(item)
    assert agent.current_scope() == "read"

    write = ToolCall(
        id="call-write",
        name="write_file",
        arguments={"file_path": "blocked.txt", "content": "no"},
    )
    result = agent.executor.execute(write, "run-scope")
    assert "Blocked" in result.output
    assert not (tmp_path / "blocked.txt").exists()

    bash = ToolCall(
        id="call-bash", name="bash", arguments={"command": "echo nope"}
    )
    assert "Blocked" in agent.executor.execute(bash, "run-scope").output

    agent._activate_work_item(None)
    result = agent.executor.execute(write, "run-scope-2")
    assert result.success
    assert (tmp_path / "blocked.txt").read_text(encoding="utf-8") == "no"


def test_edit_scope_allows_focused_verification_only(tmp_path):
    agent = Agent(
        ScriptedLLM([]),
        workspace=tmp_path,
        superagent=True,
        background_jobs=False,
        isolate_work=False,
    )
    item = agent.work_board.create("Edit", scope="edit")
    agent._activate_work_item(item)
    scope = agent.executor.scope_policy
    bash = agent.registry.get("bash")
    assert scope.allows(bash, {"command": "pytest -q"})
    assert scope.allows(bash, {"command": "ruff check ."})
    assert not scope.allows(bash, {"command": "echo arbitrary"})
    assert not scope.allows(bash, {"command": "pytest -q && rm -rf data"})
    assert scope.allows(agent.registry.get("write_file"), {})


def test_agent_acknowledges_job_notice_only_after_a_model_response(tmp_path):
    agent = Agent(
        ScriptedLLM([LLMResponse(content="noted")]),
        workspace=tmp_path,
        superagent=True,
        background_jobs=True,
        isolate_work=False,
    )
    job = agent.job_manager.start(
        "marker",
        argv=[sys.executable, "-c", "print('outbox-marker')"],
        encoding="utf-8",
    )
    agent.job_manager.wait(job.id, timeout=20)
    agent.run("continue")
    assert agent.job_manager.get(job.id).notified is True
    summary = agent.notification_outbox.summary()
    assert summary["delivered"] >= 1
    assert summary["pending"] == 0


def test_run_until_idle_consumes_a_completed_job_bounded(tmp_path):
    agent = Agent(
        ScriptedLLM([
            LLMResponse(content="first turn"),
            LLMResponse(content="wake turn"),
        ]),
        workspace=tmp_path,
        superagent=True,
        background_jobs=True,
        isolate_work=False,
    )
    pending = [{
        "id": "job-9",
        "status": "completed",
        "command": "pytest -q",
        "exit_code": 0,
        "output_tail": "3 passed",
    }]
    sequence = [[], pending, []]

    def fake_pending():
        return sequence.pop(0) if sequence else []

    agent.job_manager.pending_completed = fake_pending
    result = agent.run_until_idle("go", max_wakeups=2)
    assert result.output == "wake turn"
    assert any(
        message.get("role") == "user"
        and str(message.get("content", "")).startswith("[harness wake]")
        for message in agent.messages
    )


def test_config_parses_autonomy_rules_and_wake_settings(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "CASTORCODER_AUTONOMY_RULES",
        json.dumps([{
            "id": "cleanup",
            "title": "Cleanup",
            "instruction": "Remove dead code",
            "scope": "edit",
            "keywords": ["cleanup"],
        }]),
    )
    monkeypatch.setenv("CASTORCODER_AUTO_WAKE", "1")
    monkeypatch.setenv("CASTORCODER_MAX_WAKEUPS", "3")
    config = Config.from_env(config_path=tmp_path / "missing.toml", workspace=tmp_path)
    assert config.autonomy_rules[0]["id"] == "cleanup"
    assert config.auto_wake is True
    assert config.max_wakeups == 3

    bad = Config(
        autonomy_rules=[{"id": "bad id", "title": "x", "instruction": "x"}]
    )
    with pytest.raises(ValueError):
        bad.validate()


def test_accept_revalidates_a_proposed_inferred_mandate(tmp_path):
    rule = AutonomyRule(
        id="cleanup", title="Cleanup", instruction="Clean up", keywords=("cleanup",)
    )
    board = WorkBoard(tmp_path)
    item = board.create(
        "Proactive cleanup",
        proposed=True,
        strength="inferred",
        rules=["cleanup"],
    )
    accepted = board.accept(item["id"], HarnessPolicy(mode="observe", rules=(rule,)))
    assert accepted["status"] == "open"
    assert accepted["accepted_at"]

    disabled = AutonomyRule(
        id="cleanup",
        title="Cleanup",
        instruction="Clean up",
        keywords=("cleanup",),
        enabled=False,
    )
    another = board.create(
        "Proactive cleanup",
        proposed=True,
        strength="inferred",
        rules=["cleanup"],
    )
    with pytest.raises(ValueError, match="mandate no longer holds"):
        board.accept(another["id"], HarnessPolicy(mode="auto", rules=(disabled,)))
