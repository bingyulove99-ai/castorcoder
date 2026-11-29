"""Tests for the zero-dependency CastorCoder developer cockpit / dashboard."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

from castorcoder.dashboard.server import DashboardHandler


class DummySocket:
    """Mock socket for BaseHTTPRequestHandler testing without real network calls."""

    def __init__(self, request_bytes: bytes):
        self.rfile = io.BytesIO(request_bytes)
        self.wfile = io.BytesIO()

    def makefile(self, mode="r", buffering=-1):
        if "r" in mode:
            return self.rfile
        return self.wfile

    def sendall(self, data: bytes):
        self.wfile.write(data)


def simulate_get(handler_cls, path: str) -> tuple[int, dict[str, str], bytes]:
    raw_request = f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
    sock = DummySocket(raw_request)
    handler_cls(sock, ("127.0.0.1", 12345), MagicMock())
    output = sock.wfile.getvalue()

    # Split headers and body
    header_part, _, body = output.partition(b"\r\n\r\n")
    lines = header_part.decode("utf-8", errors="ignore").split("\r\n")
    status_line = lines[0]
    status_code = int(status_line.split()[1])

    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    return status_code, headers, body


def test_dashboard_handler_endpoints(tmp_path: Path):
    castor_dir = tmp_path / ".castorcoder"
    castor_dir.mkdir(parents=True)

    # 1. Mock memory.db
    db_file = castor_dir / "memory.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE memories ("
        "id TEXT PRIMARY KEY, kind TEXT, content TEXT, confidence REAL, "
        "source TEXT, tags TEXT, created_at REAL, updated_at REAL, superseded_by TEXT"
        ")"
    )
    conn.execute(
        "INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("m1", "gotcha", "Watch out for Windows CRLF", 0.9, "run1", "win,crlf", 1.0, 1.0, None),
    )
    conn.commit()
    conn.close()

    # 2. Mock traces
    traces_dir = castor_dir / "traces"
    traces_dir.mkdir()
    trace_file = traces_dir / "run_abc.jsonl"
    trace_file.write_text(
        json.dumps({"type": "turn.started", "run_id": "run_abc", "data": {"index": 0}}) + "\n"
        + json.dumps({"type": "tool.completed", "run_id": "run_abc", "data": {"success": True}}) + "\n",
        encoding="utf-8",
    )

    # 3. Mock gate report
    gate_file = castor_dir / "gate_report.json"
    gate_file.write_text(
        json.dumps({"verdict": "SHIP", "tier1": {"passed": True}, "tier2": {}}),
        encoding="utf-8",
    )

    class TestHandler(DashboardHandler):
        server_root = tmp_path
        workspace_root = tmp_path
        memory_db = db_file

    # Test /
    code, hdrs, body = simulate_get(TestHandler, "/")
    assert code == 200
    assert "text/html" in hdrs.get("content-type", "")
    html = body.decode("utf-8")
    assert "CastorCoder Cockpit" in html
    assert "运行轨迹" in html and "长期记忆" in html and "发布门禁" in html

    # Test /api/status
    code, hdrs, body = simulate_get(TestHandler, "/api/status")
    assert code == 200
    data = json.loads(body.decode("utf-8"))
    assert data["memory_count"] == 1
    assert data["trace_count"] == 1
    assert data["workspace"] == str(tmp_path)

    # Test /api/memories
    code, hdrs, body = simulate_get(TestHandler, "/api/memories")
    assert code == 200
    mems = json.loads(body.decode("utf-8"))
    assert len(mems) == 1
    assert mems[0]["id"] == "m1"
    assert "Windows CRLF" in mems[0]["content"]

    # Test /api/traces
    code, hdrs, body = simulate_get(TestHandler, "/api/traces")
    assert code == 200
    traces = json.loads(body.decode("utf-8"))
    assert len(traces) == 1
    assert traces[0]["run_id"] == "run_abc"

    # Test /api/traces/<id>
    code, hdrs, body = simulate_get(TestHandler, "/api/traces/run_abc")
    assert code == 200
    events = json.loads(body.decode("utf-8"))
    assert len(events) == 2
    assert events[0]["type"] == "turn.started"

    # Test /api/sessions and /api/usage
    code, hdrs, body = simulate_get(TestHandler, "/api/sessions")
    assert code == 200
    assert isinstance(json.loads(body.decode("utf-8")), list)
    code, hdrs, body = simulate_get(TestHandler, "/api/usage")
    assert code == 200
    usage = json.loads(body.decode("utf-8"))
    assert "prompt_tokens" in usage and "cost_usd" in usage

    # Test /api/gate
    code, hdrs, body = simulate_get(TestHandler, "/api/gate")
    assert code == 200
    gate_data = json.loads(body.decode("utf-8"))
    assert gate_data["verdict"] == "SHIP"

    # Test 404
    code, _, body = simulate_get(TestHandler, "/api/unknown")
    assert code == 404
    assert "not found" in body.decode("utf-8")


def test_dashboard_trace_and_usage_summaries(tmp_path: Path, monkeypatch):
    castor_dir = tmp_path / ".castorcoder"
    traces_dir = castor_dir / "traces"
    traces_dir.mkdir(parents=True)
    events = [
        {"type": "run.started", "run_id": "run", "timestamp": 1_700_000_000.0,
         "data": {"model": "test-model"}},
        {"type": "llm.completed", "run_id": "run", "timestamp": 1_700_000_001.0,
         "data": {"prompt_tokens": 120, "completion_tokens": 30, "round": 1}},
        {"type": "tool.completed", "run_id": "run", "timestamp": 1_700_000_002.0,
         "data": {"name": "bash", "success": False, "duration_ms": 900}},
        {"type": "run.completed", "run_id": "run", "timestamp": 1_700_000_002.5,
         "data": {"stop_reason": "completed", "stats": {"rounds": 1}}},
    ]
    (traces_dir / "trace_run.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n{corrupt\n",
        encoding="utf-8",
    )

    ledger = tmp_path / "usage.jsonl"
    ledger.write_text(
        json.dumps({
            "ts": "2026-11-12T10:00:00",
            "model": "test-model",
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "rounds": 1,
            "tool_calls": 1,
            "tool_failures": 1,
            "cost_usd": 0.001,
            "stop_reason": "completed",
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CASTORCODER_USAGE_LOG", str(ledger))

    class TestHandler(DashboardHandler):
        server_root = tmp_path
        workspace_root = tmp_path
        memory_db = None

    code, _, body = simulate_get(TestHandler, "/api/traces")
    assert code == 200
    traces = json.loads(body.decode("utf-8"))
    assert len(traces) == 1
    assert traces[0]["events"] == 4
    assert traces[0]["tokens_in"] == 120
    assert traces[0]["tokens_out"] == 30
    assert traces[0]["tool_calls"] == 1
    assert traces[0]["failures"] == 1
    assert traces[0]["stop_reason"] == "completed"
    assert traces[0]["started_at"] == 1_700_000_000.0
    assert traces[0]["duration_ms"] == 2500.0

    code, _, body = simulate_get(TestHandler, "/api/usage")
    usage = json.loads(body.decode("utf-8"))
    assert usage["recent"][0]["model"] == "test-model"
    assert usage["recent"][0]["tool_failures"] == 1

    code, _, body = simulate_get(TestHandler, "/api/status")
    status = json.loads(body.decode("utf-8"))
    assert status["model"] == "test-model"


def test_dashboard_shows_tokens_without_a_usage_ledger(tmp_path: Path, monkeypatch):
    from castorcoder import session as session_module

    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setenv("CASTORCODER_USAGE_LOG", str(tmp_path / "missing.jsonl"))

    traces_dir = tmp_path / ".castorcoder" / "traces"
    traces_dir.mkdir(parents=True)
    events = [
        {"type": "run.started", "run_id": "run", "timestamp": 1_700_000_000.0,
         "data": {"model": "trace-model"}},
        {"type": "llm.completed", "run_id": "run", "timestamp": 1_700_000_001.0,
         "data": {"prompt_tokens": 640, "completion_tokens": 128, "round": 1}},
        {"type": "run.completed", "run_id": "run", "timestamp": 1_700_000_002.0,
         "data": {"stop_reason": "completed", "stats": {"rounds": 1}}},
    ]
    (traces_dir / "trace_run.jsonl").write_text(
        "\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8"
    )
    session_module.save_session(
        [{"role": "user", "content": "show tokens"}],
        "trace-model",
        "token-session",
        metadata={
            "workspace": str(tmp_path.resolve()),
            "receipt": {"prompt_tokens": 640, "completion_tokens": 128},
        },
    )

    class TestHandler(DashboardHandler):
        server_root = tmp_path
        workspace_root = tmp_path
        memory_db = None

    code, _, body = simulate_get(TestHandler, "/api/usage")
    usage = json.loads(body.decode("utf-8"))
    assert code == 200
    assert usage["source"] == "traces"
    assert usage["prompt_tokens"] == 640
    assert usage["completion_tokens"] == 128
    assert usage["recent"][0]["prompt_tokens"] == 640

    code, _, body = simulate_get(TestHandler, "/api/status")
    status = json.loads(body.decode("utf-8"))
    assert status["prompt_tokens"] == 640
    assert status["completion_tokens"] == 128
    assert status["total_tokens"] == 768
    assert status["token_source"] == "traces"

    code, _, body = simulate_get(TestHandler, "/api/sessions")
    sessions = json.loads(body.decode("utf-8"))
    assert code == 200
    assert sessions[0]["prompt_tokens"] == 640
    assert sessions[0]["completion_tokens"] == 128
    assert sessions[0]["interrupted"] is False


def test_usage_from_traces_handles_missing_and_receipt_only_traces(tmp_path: Path):
    from castorcoder.dashboard.server import _usage_from_traces

    empty, rows = _usage_from_traces(tmp_path / "missing")
    assert empty["runs"] == 0 and rows == []

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    (traces_dir / "trace_receipt.jsonl").write_text(
        json.dumps({
            "type": "run.completed",
            "run_id": "run",
            "timestamp": 1_700_000_000.0,
            "data": {
                "stop_reason": "completed",
                "stats": {"prompt_tokens": 77, "completion_tokens": 11},
            },
        }) + "\n",
        encoding="utf-8",
    )
    totals, rows = _usage_from_traces(traces_dir)
    assert totals["runs"] == 1
    assert totals["prompt_tokens"] == 77
    assert totals["completion_tokens"] == 11
    assert rows[0]["rounds"] == 0


def test_start_dashboard_binds_workspace_state(tmp_path: Path):
    from castorcoder.dashboard.server import start_dashboard

    server = start_dashboard(
        port=0, host="127.0.0.1", workspace_root=tmp_path, open_browser=False
    )
    try:
        assert server.server_address[1] > 0
        assert server.RequestHandlerClass.workspace_root == tmp_path.resolve()
        assert server.RequestHandlerClass.server_root == tmp_path.resolve()
        assert server.RequestHandlerClass.memory_db is None
    finally:
        server.server_close()


def test_dashboard_exposes_work_and_jobs(tmp_path: Path):
    from castorcoder.harness.board import WorkBoard

    board = WorkBoard(tmp_path)
    item = board.create("Ship parser", objective="parse config", scope="edit")
    board.report(item["id"], "ready", "implemented", tests="pytest -q")

    class TestHandler(DashboardHandler):
        server_root = tmp_path
        workspace_root = tmp_path

    code, _, body = simulate_get(TestHandler, "/api/work")
    assert code == 200
    data = json.loads(body.decode("utf-8"))
    assert data["items"][0]["title"] == "Ship parser"
    assert data["items"][0]["stage"] == "awaiting_review"
    assert data["summary"]["needs_person"] == 1

    code, _, body = simulate_get(TestHandler, "/api/jobs")
    assert code == 200
    jobs = json.loads(body.decode("utf-8"))
    assert jobs["running"] == 0

    code, _, body = simulate_get(TestHandler, "/api/status")
    status = json.loads(body.decode("utf-8"))
    assert status["work"]["needs_person"] == 1


def simulate_post(handler_cls, path: str, payload: dict) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(payload).encode("utf-8")
    raw_request = (
        f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
    ).encode() + body
    sock = DummySocket(raw_request)
    handler_cls(sock, ("127.0.0.1", 12345), MagicMock())
    output = sock.wfile.getvalue()
    header_part, _, response_body = output.partition(b"\r\n\r\n")
    lines = header_part.decode("utf-8", errors="ignore").split("\r\n")
    status_code = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return status_code, headers, response_body


def test_dashboard_work_actions_health_and_decisions(tmp_path: Path):
    from castorcoder.harness.board import WorkBoard

    board = WorkBoard(tmp_path)
    proposed = board.create("Proposal", proposed=True, strength="explicit")
    asked = board.create("Needs answer")
    board.ask(asked["id"], "Which API?")

    class TestHandler(DashboardHandler):
        server_root = tmp_path
        workspace_root = tmp_path

    code, _, body = simulate_post(
        TestHandler, f"/api/work/{proposed['id']}/accept", {}
    )
    assert code == 200
    assert json.loads(body.decode("utf-8"))["item"]["status"] == "open"

    code, _, body = simulate_post(
        TestHandler, f"/api/work/{asked['id']}/answer", {"answer": "JSON"}
    )
    assert code == 200
    assert json.loads(body.decode("utf-8"))["item"]["attention"]["status"] == "answered"

    code, _, body = simulate_post(
        TestHandler, f"/api/work/{asked['id']}/stop", {"reason": "cancelled"}
    )
    assert code == 200
    assert json.loads(body.decode("utf-8"))["item"]["status"] == "stopped"

    code, _, body = simulate_get(TestHandler, "/api/health")
    assert code == 200
    assert "checks" in json.loads(body.decode("utf-8"))

    code, _, body = simulate_get(TestHandler, "/api/decisions")
    assert code == 200
    assert "decisions" in json.loads(body.decode("utf-8"))

    code, _, body = simulate_post(TestHandler, "/api/work/999/accept", {})
    assert code == 400
    code, _, body = simulate_post(TestHandler, "/api/jobs/job-999/kill", {})
    assert code == 404
