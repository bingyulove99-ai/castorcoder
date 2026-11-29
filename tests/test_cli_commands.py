"""Operational CLI command tests using a real Agent and local stores."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from castorcoder import cli
from castorcoder.agent import Agent
from castorcoder.config import Config
from castorcoder.evals.runner import ScriptedLLM
from castorcoder.index import CodeIndex
from castorcoder.memory import MemoryStore


def _agent(tmp_path):
    (tmp_path / "app.py").write_text(
        "class Workspace:\n"
        "    def validate_path(self, candidate):\n"
        "        return candidate\n",
        encoding="utf-8",
    )
    store = MemoryStore(tmp_path / "memory.db", workspace=str(tmp_path.resolve()))
    index = CodeIndex(tmp_path, db_path=tmp_path / "db" / "index.db", auto_build=False)
    agent = Agent(
        ScriptedLLM([]),
        workspace=tmp_path,
        memory_store=store,
        code_index=index,
    )
    return agent


def test_cli_index_search_and_memory_commands(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/index", agent, config, None)
    assert "Index updated" in capsys.readouterr().out

    assert cli._handle_command("/search validate path", agent, config, None)
    assert "app.py" in capsys.readouterr().out

    agent.memory_store.add("Always run pytest.", kind="preference")
    assert cli._handle_command("/memory search pytest", agent, config, None)
    assert "pytest" in capsys.readouterr().out
    assert cli._handle_command("/memory stats", agent, config, None)
    assert "active" in capsys.readouterr().out
    assert cli._handle_command("/memory list", agent, config, None)
    assert "pytest" in capsys.readouterr().out
    assert cli._handle_command("/memory gc", agent, config, None)
    assert "Garbage-collected" in capsys.readouterr().out


def test_cli_operational_commands(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/help", agent, config, None)
    assert cli._handle_command("/tools", agent, config, None)
    assert cli._handle_command("/skills", agent, config, None)
    assert cli._handle_command("/tasks", agent, config, None)
    assert cli._handle_command("/status", agent, config, None)
    assert cli._handle_command("/tokens", agent, config, None)
    assert cli._handle_command("/model", agent, config, None)
    assert cli._handle_command("/model new-model", agent, config, None)
    assert agent.llm.model == "new-model"
    assert cli._handle_command("/compact", agent, config, None)
    assert cli._handle_command("/diff", agent, config, None)
    assert cli._handle_command("/trace", agent, config, None)
    assert cli._handle_command("/config", agent, config, None)
    assert cli._handle_command("/reset", agent, config, None)
    assert not cli._handle_command("/unknown", agent, config, None)
    capsys.readouterr()


def test_compact_mode_command_switches_between_strategies(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    assert agent.context.mode == "static"

    assert cli._handle_command("/compact-mode", agent, config, None)
    output = capsys.readouterr().out
    assert "static" in output

    assert cli._handle_command("/compaction dynamic", agent, config, None)
    assert agent.context.mode == "dynamic"
    assert config.compaction_mode == "dynamic"
    assert "dynamic" in capsys.readouterr().out

    assert cli._handle_command("/compact-mode static", agent, config, None)
    assert agent.context.mode == "static"

    assert cli._handle_command("/compact-mode turbo", agent, config, None)
    assert "Usage" in capsys.readouterr().out
    assert agent.context.mode == "static"


def test_compact_command_acknowledges_and_compresses(tmp_path, capsys):
    from castorcoder.context import estimate_tokens

    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/compact", agent, config, None)
    assert "too short" in capsys.readouterr().out

    assert cli._handle_command("/compact zero", agent, config, None)
    assert "Usage: /compact" in capsys.readouterr().out

    for index in range(5):
        agent.messages.append({"role": "user", "content": "x" * 4000 + str(index)})
        agent.messages.append({"role": "assistant", "content": "noted " + str(index)})
    before = estimate_tokens(agent.messages)
    assert cli._handle_command("/compact", agent, config, None)
    out = capsys.readouterr().out
    assert "Compacting" in out
    assert "Compacted" in out
    assert estimate_tokens(agent.messages) < before
    assert len(agent.messages) == 6


def test_command_normalisation_accepts_ime_slash_and_case():
    assert cli._normalise_command("／compact") == "/compact"
    assert cli._normalise_command("  /COMPACT  ") == "/compact"
    assert cli._normalise_command("/search FooBar") == "/search FooBar"
    assert cli._normalise_command("普通消息") == "普通消息"


def test_cli_undo_and_disabled_stores(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path), index=False, memory=False)
    write_tool = next(tool for tool in agent.tools if tool.name == "write_file")
    write_tool.execute(file_path="created.txt", content="x")
    assert cli._handle_command("/undo", agent, config, None)
    assert not (tmp_path / "created.txt").exists()
    capsys.readouterr()

    plain = Agent(ScriptedLLM([]), workspace=tmp_path)
    assert cli._handle_command("/index", plain, config, None)
    assert "disabled" in capsys.readouterr().out
    assert cli._handle_command("/index --force", plain, config, None)
    assert "disabled" in capsys.readouterr().out
    assert cli._handle_command("/search anything", plain, config, None)
    assert "disabled" in capsys.readouterr().out
    assert cli._handle_command("/search ", plain, config, None)
    assert "disabled" in capsys.readouterr().out
    assert cli._handle_command("/memory stats", plain, config, None)
    assert "disabled" in capsys.readouterr().out


def test_cli_memory_subcommands_and_save(tmp_path, monkeypatch, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    record, _ = agent.memory_store.add("Remember this fact.", kind="fact")
    assert cli._handle_command("/memory", agent, config, None)
    assert "Remember this fact" in capsys.readouterr().out
    assert cli._handle_command(f"/memory forget {record.id}", agent, config, None)
    assert "Forgotten" in capsys.readouterr().out
    assert cli._handle_command("/memory forget missing", agent, config, None)
    assert "not found" in capsys.readouterr().out
    assert cli._handle_command("/memory search", agent, config, None)
    assert "Usage" in capsys.readouterr().out
    assert cli._handle_command("/memory nope", agent, config, None)
    assert "Usage" in capsys.readouterr().out

    monkeypatch.setattr(cli, "save_session", lambda *args, **kwargs: "session-test")
    assert cli._handle_command("/save", agent, config, None)
    assert "session-test" in capsys.readouterr().out
    monkeypatch.setattr(cli, "list_sessions", lambda: [])
    assert cli._handle_command("/sessions", agent, config, None)
    assert "No saved sessions" in capsys.readouterr().out
    assert cli._handle_command("/trace", agent, config, tmp_path / "trace.jsonl")
    # rich may wrap a long Windows path between "trace." and "jsonl".
    assert "trace.jsonl" in capsys.readouterr().out.replace("\n", "")


def test_auto_save_binds_workspace_and_marks_latest(tmp_path, monkeypatch):
    agent = _agent(tmp_path)
    agent.messages = [{"role": "user", "content": "hello"}]
    agent.session_id = "session-auto"
    config = Config(workspace=str(tmp_path))
    observed = {}

    def fake_save(messages, model, session_id=None, metadata=None, tree=None):
        observed.update(
            messages=messages,
            model=model,
            session_id=session_id,
            metadata=metadata,
            tree=tree,
        )
        return session_id or "generated"

    monkeypatch.setattr(cli, "save_session", fake_save)
    monkeypatch.setattr(
        cli, "mark_last_session", lambda workspace, session_id: observed.update(
            marked=(str(workspace), session_id)
        )
    )

    session_id = cli._save_agent_session(agent, config)
    assert session_id == "session-auto"
    assert observed["metadata"]["workspace"] == str(tmp_path.resolve())
    assert observed["marked"][1] == "session-auto"
    assert agent.session_id == "session-auto"


def test_reasoning_and_session_commands(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/reasoning brief", agent, config, None)
    assert config.reasoning_mode == "brief"
    assert cli._handle_command("/reasoning full", agent, config, None)
    assert config.reasoning_mode == "full"
    old_session = agent.session_id
    assert cli._handle_command("/new", agent, config, None)
    assert agent.session_id != old_session
    assert cli._handle_command("/session", agent, config, None)
    assert agent.session_id in capsys.readouterr().out


def test_effort_command_sets_the_thinking_level(tmp_path, capsys, monkeypatch):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    applied: list[str] = []
    agent.llm.set_reasoning_effort = applied.append

    assert cli._handle_command("/effort high", agent, config, None)
    assert config.reasoning_effort == "high"
    assert applied == ["high"]
    assert "Thinking effort" in capsys.readouterr().out

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    assert cli._handle_command("/effort", agent, config, None)
    output = capsys.readouterr().out
    assert "auto" in output and "max" in output and "high" in output
    assert "Current thinking effort" in output

    assert cli._handle_command("/effort minimal", agent, config, None)
    assert config.reasoning_effort == "low"
    capsys.readouterr()

    assert cli._handle_command("/effort turbo", agent, config, None)
    assert "Usage: /effort" in capsys.readouterr().out


def test_effort_command_opens_the_picker(monkeypatch, tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli, "pick_effort", lambda current, console=None: "max")

    assert cli._handle_command("/effort", agent, config, None)
    assert config.reasoning_effort == "max"
    assert "max" in capsys.readouterr().out


def test_resume_target_prefers_the_workspace(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "latest_session", lambda workspace=None: {"id": "from-workspace"})
    args = cli._parse_args(["--continue"])
    assert cli._resume_target(args, tmp_path) == "from-workspace"


def test_cli_index_force_and_empty_search(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    assert cli._handle_command("/index --force", agent, config, None)
    assert "Index updated" in capsys.readouterr().out
    assert cli._handle_command("/search ", agent, config, None)
    assert "Usage" in capsys.readouterr().out


def _write_session(directory, session_id, content, *, workspace, ts):
    import json

    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "id": session_id,
        "model": "deepseek-flash",
        "saved_at": "2026-11-12 10:00:00",
        "saved_at_ts": ts,
        "messages": [{"role": "user", "content": content}],
        "metadata": {"workspace": str(workspace)},
    }
    (directory / f"{session_id}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _resume_fixture(tmp_path, monkeypatch):
    from castorcoder import session as session_module

    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    workspace = tmp_path.resolve()
    _write_session(sessions_dir, "session_old", "old question", workspace=workspace, ts=1000)
    _write_session(sessions_dir, "session_new", "new question", workspace=workspace, ts=2000)
    return agent, config


def test_resume_command_restores_a_numbered_session(tmp_path, monkeypatch, capsys):
    agent, config = _resume_fixture(tmp_path, monkeypatch)

    assert cli._handle_command("/resume 2", agent, config, None)
    assert agent.session_id == "session_old"
    output = capsys.readouterr().out
    assert "Resumed" in output
    assert "old question" in output


def test_resume_command_out_of_range_number(tmp_path, monkeypatch, capsys):
    agent, config = _resume_fixture(tmp_path, monkeypatch)

    assert cli._handle_command("/resume 9", agent, config, None)
    assert "No session #9" in capsys.readouterr().out


def test_resume_command_opens_the_picker(tmp_path, monkeypatch):
    agent, config = _resume_fixture(tmp_path, monkeypatch)
    seen = {}

    def fake_pick(sessions, **kwargs):
        seen["ids"] = [item["id"] for item in sessions]
        seen["current"] = kwargs.get("current_id")
        return sessions[1]

    monkeypatch.setattr(cli, "pick_session", fake_pick)
    before = agent.session_id
    assert cli._handle_command("/resume", agent, config, None)
    assert seen["ids"] == ["session_new", "session_old"]
    assert seen["current"] == before
    assert agent.session_id == "session_old"


def test_resume_command_cancel_keeps_the_current_session(tmp_path, monkeypatch, capsys):
    agent, config = _resume_fixture(tmp_path, monkeypatch)
    agent.session_id = "session_current"
    monkeypatch.setattr(cli, "pick_session", lambda *args, **kwargs: None)

    assert cli._handle_command("/resume", agent, config, None)
    assert agent.session_id == "session_current"
    assert "cancelled" in capsys.readouterr().out.lower()


def test_sessions_command_renders_a_numbered_table(tmp_path, monkeypatch, capsys):
    agent, _config = _resume_fixture(tmp_path, monkeypatch)
    agent.session_id = "session_new"

    assert cli._handle_command("/sessions", agent, Config(workspace=str(tmp_path)), None)
    output = capsys.readouterr().out
    assert "old question" in output and "new question" in output
    assert "* = current session" in output


def test_bare_resume_uses_latest_outside_a_terminal(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "list_sessions", lambda limit=50, workspace=None: [{"id": "newest"}])
    args = cli._parse_args(["--resume"])
    assert args.resume == "__pick__"
    assert cli._resume_target(args, tmp_path) == "newest"


def test_rounds_command_shows_and_updates_the_limit(tmp_path, capsys):
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    assert agent.max_rounds == 200

    assert cli._handle_command("/rounds", agent, config, None)
    assert "200" in capsys.readouterr().out

    assert cli._handle_command("/rounds 350", agent, config, None)
    assert agent.max_rounds == 350
    assert config.max_rounds == 350
    capsys.readouterr()

    assert cli._handle_command("/rounds zero", agent, config, None)
    assert "Usage" in capsys.readouterr().out
    assert cli._handle_command("/rounds 5000", agent, config, None)
    assert "Usage" in capsys.readouterr().out
    assert agent.max_rounds == 350


def test_dashboard_command_reuses_the_background_cockpit(tmp_path, capsys, monkeypatch):
    server = MagicMock()
    server.server_address = ("127.0.0.1", 8123)

    class FakeThread:
        def __init__(self, target=None, **kwargs):
            self.target = target
            self.daemon = kwargs.get("daemon", False)

        def start(self):
            return None

    monkeypatch.setattr(cli.threading, "Thread", FakeThread)
    monkeypatch.setitem(cli._DASHBOARD, "server", None)
    monkeypatch.setitem(cli._DASHBOARD, "url", "")
    agent = _agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    with patch(
        "castorcoder.dashboard.server.start_dashboard", return_value=server
    ) as start:
        assert cli._handle_command("/dashboard 8123", agent, config, None)
        assert "8123" in capsys.readouterr().out
        start.assert_called_once()
        assert start.call_args.kwargs["server_root"] == tmp_path.resolve()
        assert start.call_args.kwargs["workspace_root"] == tmp_path.resolve()

        assert cli._handle_command("/dashboard", agent, config, None)
        assert start.call_count == 1
        capsys.readouterr()

    with patch(
        "castorcoder.dashboard.server.start_dashboard", side_effect=OSError("in use")
    ):
        monkeypatch.setitem(cli._DASHBOARD, "server", None)
        monkeypatch.setitem(cli._DASHBOARD, "url", "")
        assert cli._handle_command("/dashboard", agent, config, None)
        assert "could not bind" in capsys.readouterr().out


def test_transcript_replays_full_messages_without_truncation(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    stream = io.StringIO()
    monkeypatch.setattr(
        cli, "console",
        Console(file=stream, width=200, force_terminal=False, color_system=None),
    )
    agent = _agent(tmp_path)
    long_text = "begin " + ("detail " * 60) + "END-MARKER"
    agent.messages = [
        {"role": "user", "content": long_text},
        {"role": "assistant", "content": "Working on it."},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"file_path": "app.py"}'},
        }]},
        {"role": "tool", "tool_call_id": "c1", "content": "tool output preview"},
    ]

    cli._print_transcript(agent)
    output = stream.getvalue()

    assert "END-MARKER" in output
    assert "Working on it." in output
    assert "-> read_file" in output
    assert "<- read_file: tool output preview" in output
    assert "Last messages" not in output


def test_transcript_can_limit_to_recent_turns(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    stream = io.StringIO()
    monkeypatch.setattr(
        cli, "console",
        Console(file=stream, width=120, force_terminal=False, color_system=None),
    )
    agent = _agent(tmp_path)
    agent.messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
    ]
    cli._print_transcript(agent, turns=1)
    output = stream.getvalue()
    assert "second question" in output
    assert "first question" not in output


def test_work_and_jobs_commands(tmp_path, monkeypatch):
    import io
    import sys

    from rich.console import Console

    stream = io.StringIO()
    monkeypatch.setattr(
        cli, "console",
        Console(file=stream, width=160, force_terminal=False, color_system=None),
    )
    agent = Agent(ScriptedLLM([]), workspace=tmp_path, superagent=True)
    config = Config(workspace=str(tmp_path))

    board = agent.work_board
    item = board.create("Ship parser", scope="edit")
    board.report(item["id"], "ready", "implemented", tests="pytest -q")
    board.ask(item["id"], "Keep compatibility?", ["yes", "no"])
    assert cli._handle_command("/work", agent, config, None)
    output = stream.getvalue()
    assert "W1" in output and "awaiting answer" in output
    assert "Keep compatibility?" in output

    assert cli._handle_command("/work answer 1 yes", agent, config, None)
    assert board.get(1)["attention"]["status"] == "answered"
    stream.seek(0)
    stream.truncate(0)

    assert cli._handle_command("/work show 1", agent, config, None)
    assert "objective" in stream.getvalue() or "W1" in stream.getvalue()
    stream.seek(0)
    stream.truncate(0)

    assert cli._handle_command("/jobs", agent, config, None)
    assert "No background jobs." in stream.getvalue()
    job = agent.job_manager.start(
        "echo cli-job",
        argv=[sys.executable, "-c", "print('cli-job-marker')"],
        encoding="utf-8",
    )
    agent.job_manager.wait(job.id, timeout=20)
    stream.seek(0)
    stream.truncate(0)
    assert cli._handle_command("/jobs output job-1", agent, config, None)
    assert "cli-job-marker" in stream.getvalue()


def test_resume_can_defer_banner_and_transcript_until_after_startup(tmp_path, monkeypatch, capsys):
    agent, config = _resume_fixture(tmp_path, monkeypatch)
    assert cli._restore_session(
        agent, config, "session_new", defer_display=True
    )
    output = capsys.readouterr().out
    assert "Resumed" not in output

    deferred = getattr(agent, "_deferred_resume", None)
    assert callable(deferred)
    deferred()
    output = capsys.readouterr().out
    assert "Resumed" in output
    assert "new question" in output


def test_cli_work_rules_decisions_autonomy_and_health(tmp_path, capsys):
    agent = Agent(
        ScriptedLLM([]),
        workspace=tmp_path,
        superagent=True,
        background_jobs=False,
        isolate_work=False,
        autonomy_mode="auto",
        autonomy_rules=[{
            "id": "cleanup",
            "title": "Routine cleanup",
            "instruction": "Remove dead code",
            "scope": "edit",
            "keywords": ["cleanup"],
        }],
    )
    config = Config(workspace=str(tmp_path))
    tool = next(item for item in agent.tools if item.name == "work_item")
    assert "open" in tool.execute(
        "create", title="Proactive cleanup", strength="inferred"
    )

    assert cli._handle_command("/work rules", agent, config, None)
    assert "cleanup" in capsys.readouterr().out

    assert cli._handle_command("/work decisions", agent, config, None)
    assert "matched cleanup" in capsys.readouterr().out

    assert cli._handle_command("/work activate 1", agent, config, None)
    assert agent.active_work_id == 1
    assert "Active mandate" in capsys.readouterr().out

    assert cli._handle_command("/autonomy", agent, config, None)
    assert "auto" in capsys.readouterr().out
    assert cli._handle_command("/autonomy observe", agent, config, None)
    assert agent.harness_policy.mode == "observe"
    assert "Autonomy mode" in capsys.readouterr().out

    assert cli._handle_command("/health", agent, config, None)
    out = capsys.readouterr().out
    assert "work-board" in out and "autonomy" in out

    assert cli._handle_command("/work assignments 1", agent, config, None)
    assert "No assignments" in capsys.readouterr().out


def _branch_agent(tmp_path):
    from castorcoder.session_tree import SessionTree

    agent = _agent(tmp_path)
    tree = SessionTree()
    tree.record_turn([
        {"role": "user", "content": "question one"},
        {"role": "assistant", "content": "answer one"},
    ])
    tree.record_turn([
        {"role": "user", "content": "question two"},
        {"role": "assistant", "content": "answer two"},
    ])
    agent.session_tree = tree
    agent.messages = tree.messages_for(tree.current)
    return agent, tree


def test_tree_and_rewind_commands(tmp_path, capsys):
    agent, tree = _branch_agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/tree", agent, config, None)
    out = capsys.readouterr().out
    assert "t1" in out and "t2" in out
    assert "question two" in out

    assert cli._handle_command("/rewind 1", agent, config, None)
    out = capsys.readouterr().out
    assert "Rewound" in out
    assert "restored conversation" in out
    assert agent.messages == [
        {"role": "user", "content": "question one"},
        {"role": "assistant", "content": "answer one"},
    ]
    assert tree.current == "t1"

    # The old continuation is still a node, so it can be selected again.
    assert cli._handle_command("/rewind t2", agent, config, None)
    assert agent.messages[-1]["content"] == "answer two"
    assert tree.current == "t2"


def test_rewind_rejects_unknown_and_current_turns(tmp_path, capsys):
    agent, tree = _branch_agent(tmp_path)
    config = Config(workspace=str(tmp_path))

    assert cli._handle_command("/rewind nope", agent, config, None)
    assert "Unknown turn" in capsys.readouterr().out
    assert cli._handle_command("/rewind t2", agent, config, None)
    assert "Already at turn" in capsys.readouterr().out


def test_rewind_picker_selects_a_turn(monkeypatch, tmp_path):
    agent, tree = _branch_agent(tmp_path)
    config = Config(workspace=str(tmp_path))
    seen = {}

    def fake_pick(rows, **kwargs):
        seen["ids"] = [row["id"] for row in rows]
        return rows[0]

    monkeypatch.setattr(cli, "pick_tree_node", fake_pick)
    assert cli._handle_command("/rewind", agent, config, None)

    assert seen["ids"] == ["t1", "t2"]
    assert tree.current == "t1"


def test_tree_for_session_uses_the_flat_messages_after_compaction():
    from castorcoder.session_tree import SessionTree

    tree = SessionTree()
    tree.record_turn([
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first"},
    ])
    tree.record_turn([
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "second"},
    ])
    compacted = [
        {"role": "assistant", "content": "summary of one and two"},
    ]

    restored = cli._tree_for_session({"tree": tree.to_dict()}, compacted)

    assert restored.current == "t2"
    assert restored.messages_for(restored.current) == compacted
    # The earlier turn is still reachable with its original detail.
    assert restored.rewind("t1")[1]["content"] == "first"


def test_restore_session_recovers_an_interrupted_journal(tmp_path, monkeypatch, capsys):
    from castorcoder import session as session_module
    from castorcoder.session import load_journal, write_journal

    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    write_journal(
        [
            {"role": "user", "content": "finish the parser"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call-1", "function": {"name": "bash"}}],
            },
        ],
        "scripted",
        "interrupted-run",
        workspace=tmp_path,
        status="interrupted",
    )

    agent = Agent(ScriptedLLM([]), workspace=tmp_path)
    config = Config(workspace=str(tmp_path))
    assert cli._restore_session(
        agent, config, "interrupted-run", recap=False
    )
    assert agent.session_id == "interrupted-run"
    assert agent.messages[0]["content"] == "finish the parser"
    assert agent.messages[-1]["role"] == "tool"
    assert "Interrupted" in agent.messages[-1]["content"]
    assert "interrupted" in agent._recovery_note
    assert "Recovered an interrupted run" in capsys.readouterr().out

    saved = cli._save_agent_session(agent, config, force=True)
    assert saved == "interrupted-run"
    assert load_journal(saved) is None


def test_restore_session_reports_a_missing_conversation(tmp_path, capsys):
    agent = Agent(ScriptedLLM([]), workspace=tmp_path)
    config = Config(workspace=str(tmp_path))
    assert cli._restore_session(agent, config, "does-not-exist", recap=False) is False
    assert "not found" in capsys.readouterr().out


def test_banner_points_at_an_interrupted_conversation(
    tmp_path, monkeypatch, capsys
):
    agent = Agent(ScriptedLLM([]), workspace=tmp_path)
    config = Config(workspace=str(tmp_path))
    monkeypatch.setattr(
        cli,
        "latest_session",
        lambda workspace=None: {"id": "interrupted", "interrupted": True},
    )
    cli._print_banner(agent, config, None)
    output = capsys.readouterr().out
    assert "interrupted conversation" in output
    assert "castorcoder -c" in output


def test_split_search_arguments_supports_as_of():
    assert cli._split_search_arguments("validate path --as-of 2024-03-01") == (
        "validate path",
        "2024-03-01",
    )
    assert cli._split_search_arguments("--as-of=2024-03-01 validate path") == (
        "validate path",
        "2024-03-01",
    )
    assert cli._split_search_arguments("plain query") == ("plain query", None)
    assert cli._split_search_arguments("--at 2024-03 retry") == ("retry", "2024-03")
