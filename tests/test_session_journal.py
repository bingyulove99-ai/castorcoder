"""Crash-safe session journal and interrupted-turn recovery tests."""

from __future__ import annotations

import json

import pytest

from castorcoder import session as session_module
from castorcoder.agent import Agent
from castorcoder.llm import LLMResponse
from castorcoder.session import (
    clear_journal,
    latest_session,
    list_sessions,
    load_journal,
    repair_interrupted_messages,
    save_session,
    write_journal,
)


def _isolate(monkeypatch, tmp_path):
    current = tmp_path / "sessions"
    monkeypatch.setattr(session_module, "SESSIONS_DIR", current)
    return current


class _InterruptingLLM:
    model = "interrupting"
    total_prompt_tokens = 0
    total_completion_tokens = 0

    @property
    def estimated_cost(self):
        return None

    def chat(self, messages, tools=None, on_token=None, **kwargs):
        raise KeyboardInterrupt


class _PlainLLM:
    model = "plain"
    total_prompt_tokens = 0
    total_completion_tokens = 0

    @property
    def estimated_cost(self):
        return None

    def chat(self, messages, tools=None, on_token=None, **kwargs):
        return LLMResponse(content="done")


def test_journal_round_trip_and_clear(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    session_id = write_journal(
        [{"role": "user", "content": "build the parser"}],
        "model",
        "crash-1",
        workspace=tmp_path,
        run_id="run-1",
        status="running",
    )
    journal = load_journal(session_id)
    assert journal is not None
    assert journal["messages"][0]["content"] == "build the parser"
    assert journal["metadata"]["status"] == "running"
    assert journal["metadata"]["run_id"] == "run-1"
    assert clear_journal(session_id)
    assert load_journal(session_id) is None
    assert not clear_journal(session_id)


def test_interrupted_journal_becomes_the_resume_target(tmp_path, monkeypatch):
    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    saved = save_session(
        [
            {"role": "user", "content": "first prompt"},
            {"role": "assistant", "content": "first answer"},
        ],
        "model",
        "resume-me",
        metadata={"workspace": str(workspace.resolve())},
    )
    write_journal(
        [
            {"role": "user", "content": "first prompt"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second prompt that was interrupted"},
        ],
        "model",
        saved,
        workspace=workspace,
        status="interrupted",
    )

    listed = list_sessions(workspace=workspace)
    assert listed[0]["id"] == saved
    assert listed[0]["interrupted"] is True
    assert "interrupted" in listed[0]["preview"]
    assert latest_session(workspace)["id"] == saved
    assert latest_session(workspace)["interrupted"] is True


def test_journal_wins_when_the_timestamp_ties(tmp_path, monkeypatch):
    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    frozen = 1_800_000_000.0
    monkeypatch.setattr(session_module.time, "time", lambda: frozen)

    saved = save_session(
        [{"role": "user", "content": "first prompt"}],
        "model",
        "tie-break",
        metadata={"workspace": str(workspace.resolve())},
    )
    write_journal(
        [
            {"role": "user", "content": "first prompt"},
            {"role": "user", "content": "second prompt that was interrupted"},
        ],
        "model",
        saved,
        workspace=workspace,
        status="interrupted",
    )

    listed = list_sessions(workspace=workspace)
    assert listed[0]["id"] == saved
    assert listed[0]["interrupted"] is True
    assert latest_session(workspace)["interrupted"] is True


def test_repair_fills_missing_tool_results():
    messages = [
        {"role": "user", "content": "fix it"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call-1", "function": {"name": "bash"}},
                {"id": "call-2", "function": {"name": "read_file"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "partial"},
    ]
    repaired = repair_interrupted_messages(messages)
    assert len(repaired) == 4
    assert repaired[-1]["tool_call_id"] == "call-2"
    assert "Interrupted" in repaired[-1]["content"]
    # The original list is not mutated.
    assert len(messages) == 3

    orphaned = repair_interrupted_messages(
        [
            {"role": "tool", "tool_call_id": "gone", "content": "old"},
            {"role": "user", "content": "hello"},
        ]
    )
    assert orphaned == [{"role": "user", "content": "hello"}]


def test_agent_checkpoints_a_run_killed_mid_flight(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    agent = Agent(
        _InterruptingLLM(),
        workspace=tmp_path,
        session_id="killed-run",
        journal=True,
    )
    with pytest.raises(KeyboardInterrupt):
        agent.run("long task that never answers")

    journal = load_journal("killed-run")
    assert journal is not None
    assert journal["metadata"]["status"] == "interrupted"
    assert journal["messages"][0]["role"] == "user"
    assert "long task" in journal["messages"][0]["content"]


def test_agent_marks_a_completed_run_complete(tmp_path, monkeypatch):
    _isolate(monkeypatch, tmp_path)
    agent = Agent(
        _PlainLLM(),
        workspace=tmp_path,
        session_id="finished-run",
        journal=True,
    )
    agent.run("say done")
    journal = load_journal("finished-run")
    assert journal is not None
    assert journal["metadata"]["status"] == "complete"
    assert journal["messages"][-1]["content"] == "done"


def test_journal_discovery_filters_workspaces_and_tolerates_corruption(
    tmp_path, monkeypatch
):
    from castorcoder.session import list_journals

    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    alpha = tmp_path / "alpha"
    beta = tmp_path / "beta"
    alpha.mkdir()
    beta.mkdir()
    write_journal(
        [{"role": "user", "content": "alpha work"}],
        "model",
        "alpha-journal",
        workspace=alpha,
        status="running",
    )
    (current / "broken.journal.json").write_text("{not json", encoding="utf-8")
    (current / "shape.journal.json").write_text(
        json.dumps({"messages": "wrong"}), encoding="utf-8"
    )

    assert [item["id"] for item in list_journals(workspace=alpha)] == ["alpha-journal"]
    assert list_journals(workspace=beta) == []
    assert list_journals(workspace=alpha)[0]["run_status"] == "running"
    assert write_journal([], "model", "../unsafe id") == "unsafe-id"


def test_latest_session_prefers_a_newer_pointer_journal(tmp_path, monkeypatch):
    from castorcoder.session import mark_last_session

    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    saved = save_session(
        [{"role": "user", "content": "saved turn"}],
        "model",
        "pointer-session",
        metadata={"workspace": str(workspace.resolve())},
    )
    mark_last_session(workspace, saved)
    write_journal(
        [
            {"role": "user", "content": "saved turn"},
            {"role": "assistant", "content": "working"},
            {"role": "user", "content": "killed prompt"},
        ],
        "model",
        saved,
        workspace=workspace,
        status="interrupted",
    )
    latest = latest_session(workspace)
    assert latest["id"] == saved
    assert latest["interrupted"] is True
    assert "killed prompt" in latest["preview"]


def test_session_scanning_tolerates_corrupt_files_and_pointer(tmp_path, monkeypatch):
    from castorcoder.session import delete_session, mark_last_session

    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (current / "corrupt.json").write_text("{broken", encoding="utf-8")
    (current / "wrong-shape.json").write_text("[]", encoding="utf-8")
    (current / "last_session.json").write_text("{broken", encoding="utf-8")

    save_session(
        [{"role": "user", "content": "ok"}],
        "model",
        "ok-session",
        metadata={"workspace": str(workspace.resolve())},
    )
    assert [item["id"] for item in list_sessions(workspace=workspace)] == ["ok-session"]

    # Corrupt pointer data is replaced rather than crashing.
    mark_last_session(workspace, "ok-session")
    assert latest_session(workspace)["id"] == "ok-session"
    # No workspace shows the newest saved session across projects.
    assert latest_session(None) is not None

    def broken_path(*args, **kwargs):
        raise ValueError("bad")

    monkeypatch.setattr(session_module, "_session_path", broken_path)
    assert delete_session("bad-id") is False


def test_journal_is_ignored_when_the_saved_session_is_newer(tmp_path, monkeypatch):
    current = _isolate(monkeypatch, tmp_path)
    current.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    write_journal(
        [{"role": "user", "content": "old checkpoint"}],
        "model",
        "same-id",
        workspace=workspace,
        status="interrupted",
    )
    saved = save_session(
        [{"role": "user", "content": "newer saved turn"}],
        "model",
        "same-id",
        metadata={"workspace": str(workspace.resolve())},
    )
    data = json.loads(
        (current / f"{saved}.journal.json").read_text(encoding="utf-8")
    )
    # Force the checkpoint into the past so the saved file wins.
    data["saved_at_ts"] = 1.0
    (current / f"{saved}.journal.json").write_text(
        json.dumps(data), encoding="utf-8"
    )
    listed = list_sessions(workspace=workspace)
    assert listed[0]["interrupted"] is False
    assert listed[0]["preview"].startswith("newer saved")
