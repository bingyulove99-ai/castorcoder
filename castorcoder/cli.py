"""CastorCoder terminal interface and operational commands."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory, InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

try:  # Windows-only failure mode, but the class imports everywhere.
    from prompt_toolkit.output.win32 import NoConsoleScreenBufferError
except Exception:  # pragma: no cover - depends on prompt_toolkit build
    class NoConsoleScreenBufferError(Exception):
        pass
from rich import box
from rich.console import Console
from rich.json import JSON
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import __version__
from .agent import Agent
from .config import Config
from .context import estimate_tokens
from .harness.models import STAGE_LABELS, item_stage
from .llm import LLM, LiteLLM
from .metrics import UsageLedger
from .picker import (
    pick_effort,
    pick_session,
    pick_tree_node,
    short_time,
    truncate_text,
    workspace_name,
)
from .reasoning import EFFORT_LEVELS, EFFORT_SUMMARY, canonical_effort
from .session import (
    INTERRUPTED_NOTE,
    clear_journal,
    latest_session,
    list_sessions,
    load_journal,
    load_session,
    load_session_data,
    mark_last_session,
    new_session_id,
    repair_interrupted_messages,
    save_session,
)
from .session_tree import SessionTree
from .ui import LiveRenderer, brand_mark
from .workspace import Workspace

console = Console()

# The REPL can host the cockpit on a daemon thread so ``/dashboard`` works
# without leaving the conversation.  A second invocation reuses it.
_DASHBOARD: dict[str, object] = {"server": None, "thread": None, "url": ""}


def _start_dashboard_background(
    port: int, workspace: Path, *, open_browser: bool = True
) -> str:
    """Start the local cockpit on a background thread and return its URL."""

    from .dashboard.server import start_dashboard

    running = _DASHBOARD.get("url")
    if _DASHBOARD.get("server") is not None and running:
        return str(running)
    server = start_dashboard(
        port=port,
        workspace_root=workspace,
        server_root=workspace,
        open_browser=open_browser,
    )
    thread = threading.Thread(
        target=server.serve_forever,
        name="castorcoder-dashboard",
        daemon=True,
    )
    thread.start()
    url = f"http://127.0.0.1:{int(server.server_address[1])}"
    _DASHBOARD.update({"server": server, "thread": thread, "url": url})
    return url


class SafeFileHistory(FileHistory):
    """FileHistory that degrades gracefully on permission or filesystem errors."""

    def store_string(self, string: str) -> None:
        with contextlib.suppress(OSError):
            super().store_string(string)

    def load_history_strings(self):
        try:
            yield from super().load_history_strings()
        except OSError:
            return


# Warm blue frame + cyan caret.  Keep the prompt ASCII: a GBK console cannot
# encode the typographic arrows that look nicer on UTF-8 terminals.
_INPUT_STYLE = Style.from_dict({
    "frame.border": "#3b82f6",
    "frame.label": "bold #22d3ee",
    "prompt": "bold #22d3ee",
    "prompt.continuation": "#3b82f6",
})


def _make_prompt_session(
    history, bindings: KeyBindings, *, input=None, output=None
) -> PromptSession:
    """Build the framed input line used by the interactive REPL.

    ``show_frame`` keeps a real border around the prompt and leaves it in the
    scrollback after submission, so each turn is visually separated from the
    answer that follows.  The label lives in the prompt itself because
    ``PromptSession`` does not expose the frame title.
    """

    options = dict(
        history=history,
        key_bindings=bindings,
        input=input,
        output=output,
        multiline=True,
        style=_INPUT_STYLE,
        prompt_continuation=(
            lambda width, line_number, is_soft_wrap: FormattedText(
                [("class:prompt.continuation", " " * max(0, width))]
            )
        ),
    )
    try:
        return PromptSession(show_frame=True, **options)
    except TypeError:
        # prompt_toolkit versions before the framed prompt fall back to the
        # plain input line instead of failing to start.
        return PromptSession(**options)


_INPUT_MESSAGE = FormattedText([("class:prompt", "You > ")])


def _print_banner(agent: Agent, config: Config, trace_path: Path | None) -> None:
    """Welcome screen: beaver mark, run context, and the essential hints."""

    info = Table.grid(padding=(0, 2))
    info.add_column(style="dim", justify="right", no_wrap=True)
    info.add_column(overflow="fold")
    info.add_row("model", f"[cyan]{config.model}[/cyan]")
    info.add_row("workspace", f"[cyan]{agent.workspace.root}[/cyan]")
    info.add_row("session", f"[cyan]{agent.session_id}[/cyan]")
    info.add_row("policy", f"[yellow]{config.permission_mode}[/yellow]")
    info.add_row(
        "effort",
        f"[cyan]{config.reasoning_effort}[/cyan] [dim]thinking, /effort to change[/dim]",
    )
    info.add_row("reasoning", f"[cyan]{config.reasoning_mode}[/cyan] [dim]display[/dim]")
    info.add_row(
        "compact",
        f"[cyan]{config.compaction_mode}[/cyan] "
        "[dim]context mode, /compact-mode to switch[/dim]",
    )
    info.add_row("rounds", f"[cyan]{config.max_rounds}[/cyan] [dim]per turn[/dim]")
    if agent.work_board is not None:
        summary = agent.work_board.summary()
        info.add_row(
            "work",
            f"[cyan]{summary['open']}[/cyan] [dim]open[/dim]"
            + (
                f" [yellow]{summary['needs_person']} need(s) you[/yellow]"
                if summary["needs_person"]
                else " [dim]0 need you[/dim]"
            )
            + f" [dim]autonomy {config.autonomy_mode}"
            f" · {len(agent.harness_policy.enabled_rules())} rule(s)[/dim]",
        )
    if agent.job_manager is not None:
        jobs = agent.job_manager.summary()
        info.add_row(
            "jobs",
            f"[cyan]{jobs['running']}[/cyan] [dim]running[/dim] "
            f"[dim]{jobs['completed']} done, {jobs['failed']} failed[/dim]",
        )
    if trace_path:
        info.add_row("trace", f"[dim]{trace_path}[/dim]")

    if console.width >= 68:
        layout = Table.grid(padding=(0, 4))
        layout.add_column(no_wrap=True)
        layout.add_column(overflow="fold")
        layout.add_row(brand_mark(), info)
        body = layout
    else:
        body = info

    subtitle = (
        "[dim]/help commands  ·  /resume restore a chat  ·  quit exit[/dim]"
        if console.width >= 78
        else "[dim]/help  ·  /resume  ·  quit[/dim]"
    )
    console.print(
        Panel(
            body,
            title="[bold #22d3ee]CastorCoder[/] [dim]v" + __version__ + "[/]",
            subtitle=subtitle,
            border_style="#3b82f6",
            padding=(0, 1),
        )
    )
    console.print(
        "[dim]Sessions save automatically; [bold]castorcoder -c[/bold] resumes the "
        "latest one and [bold]castorcoder -r[/bold] lets you pick. "
        "[bold]/dashboard[/bold] opens the trace cockpit.[/dim]"
    )
    try:
        latest = latest_session(agent.workspace.root)
    except Exception:
        latest = None
    if (
        isinstance(latest, dict)
        and latest.get("interrupted")
        and latest.get("id") != agent.session_id
    ):
        console.print(
            f"[yellow]An interrupted conversation is available:[/yellow] "
            f"[cyan]{latest.get('id')}[/cyan] "
            "[dim](castorcoder -c, or /resume)[/dim]"
        )



def _tolerant_stdio() -> None:
    """Keep a legacy Windows console from corrupting formatted output.

    Terminals in a GBK/cp936 locale cannot encode many glyphs the renderer
    emits (Markdown bullets, box-drawing, the status spinner); the original
    code wrote them directly and died with UnicodeEncodeError in the middle of
    a run.  When the stream's codec cannot represent common typography, switch
    it to UTF-8; otherwise keep the codec and only replace the unencodable
    characters.
    """

    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            encoding = getattr(stream, "encoding", None) or "utf-8"
            try:
                "•".encode(encoding)
            except (UnicodeEncodeError, LookupError):
                stream.reconfigure(encoding="utf-8", errors="replace")
            else:
                stream.reconfigure(errors="replace")


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="castorcoder",
        description="Observable, workspace-safe AI coding agent inspired by Claude Code.",
    )
    parser.add_argument("-m", "--model", help="Model name")
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", help="API key (environment variables are preferred)")
    parser.add_argument("-p", "--prompt", help="One-shot prompt")
    parser.add_argument(
        "-r",
        "--resume",
        nargs="?",
        const="__pick__",
        metavar="ID",
        help="Resume a saved session; no value opens the interactive picker",
    )
    parser.add_argument("-c", "--continue", dest="continue_session", action="store_true", help="Resume this workspace's most recent session")
    parser.add_argument("-w", "--workspace", help="Workspace root (default: current directory)")
    parser.add_argument("--reasoning", choices=["brief", "full", "off"], help="How much model reasoning to show (default: brief)")
    parser.add_argument("--reasoning-chars", type=int, help="Characters of reasoning shown in brief mode (default 220)")
    parser.add_argument(
        "--effort",
        choices=list(EFFORT_LEVELS),
        help="How hard the model should think: auto, off, low, medium, high, max (default: auto)",
    )
    parser.add_argument("--no-web", action="store_true", help="Disable web_search and web_fetch")
    parser.add_argument("--no-ask", action="store_true", help="Disable the ask_user tool")
    parser.add_argument(
        "--no-superagent", action="store_true",
        help="Disable work items, background jobs and recovery notes",
    )
    parser.add_argument(
        "--autonomy", choices=["off", "observe", "auto"], metavar="MODE",
        help="Autonomy for inferred work: off, observe, or auto (default: observe)",
    )
    parser.add_argument(
        "--work-scope", choices=["read", "edit", "execute", "full"], metavar="SCOPE",
        help="Default mandate scope for a work item (default: edit)",
    )
    parser.add_argument(
        "--no-background-jobs", action="store_true",
        help="Disable the background_job tool",
    )
    parser.add_argument(
        "--no-isolate", action="store_true",
        help="Dispatch workers in the main checkout instead of a Git worktree",
    )
    parser.add_argument(
        "--worktree-prepare", metavar="COMMAND",
        help="Command run once in a new work item worktree (e.g. 'uv sync')",
    )
    parser.add_argument(
        "--auto-wake", action="store_true",
        help="Continue automatically when a background job finishes (bounded)",
    )
    parser.add_argument("--no-trim", action="store_true", help="Do not shorten old tool results between rounds")
    parser.add_argument("--no-save", action="store_true", help="Disable automatic session saving")
    parser.add_argument("--no-status", action="store_true", help="Disable the live status line")
    parser.add_argument(
        "--permission-mode",
        choices=["plan", "workspace", "full_access"],
        help="Tool permission policy",
    )
    parser.add_argument("--max-cost", type=float, help="Stop before exceeding estimated USD cost")
    parser.add_argument(
        "--max-rounds",
        type=int,
        help="Maximum model/tool rounds per turn (default: 200, max 2000)",
    )
    parser.add_argument("--trace", action="store_true", help="Write structured JSONL runtime events (on by default)")
    parser.add_argument("--no-trace", action="store_true", help="Do not write JSONL runtime traces")
    parser.add_argument("--config", help="Path to config TOML")
    parser.add_argument("--doctor", action="store_true", help="Check configuration without calling a model")
    parser.add_argument("--no-index", action="store_true", help="Disable code index tools")
    parser.add_argument("--no-memory", action="store_true", help="Disable long-term memory")
    parser.add_argument(
        "--evolve",
        action="store_true",
        help="Enable self-evolution (evolving playbook + procedural memory)",
    )
    parser.add_argument(
        "--evolution-mode",
        choices=["off", "observe", "auto"],
        metavar="MODE",
        help="Self-evolution: off, observe (proposals only), or auto (default: observe)",
    )
    parser.add_argument("--rebuild-index", action="store_true", help="Force a full workspace index rebuild")
    parser.add_argument("--mcp", action="store_true", help="Start MCP servers from config")
    parser.add_argument("--approve", action="store_true", help="Ask interactively before blocked tools")
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="subcommand")

    # dashboard subcommand
    dash_p = subparsers.add_parser("dashboard", help="Start local developer cockpit web interface")
    dash_p.add_argument("--port", type=int, default=7777, help="Port to bind (default 7777)")
    dash_p.add_argument("--host", default="127.0.0.1", help="Host to bind (default 127.0.0.1)")
    dash_p.add_argument("-w", "--workspace", help="Workspace root (default: current directory)")
    dash_p.add_argument("--open", action="store_true", help="Open browser automatically")

    # gate subcommand
    gate_p = subparsers.add_parser("gate", help="Run multi-tier production release gate")
    gate_p.add_argument("-w", "--workspace", help="Workspace root (default: current directory)")
    gate_p.add_argument("--report", help="Path to write gate_report.json")
    gate_p.add_argument("--skip-tier2", action="store_true", help="Skip offline benchmark tier")
    gate_p.add_argument("--skip-tier3", action="store_true", help="Skip quality/safety suite")
    gate_p.add_argument("--live", action="store_true", help="Run the live engineering benchmark tier")
    gate_p.add_argument("--baseline", help="Previous JSON report for regression comparison")
    gate_p.add_argument("--tolerance", type=float, default=0.02, help="Pass@1 noise tolerance")

    # graph subcommand
    graph_p = subparsers.add_parser("graph", help="Run deterministic wave-based workflow")
    graph_p.add_argument("workflow", choices=["fix", "review"], help="Workflow type: fix or review")
    graph_p.add_argument("-p", "--prompt", required=True, help="Task prompt or problem description")
    graph_p.add_argument("-w", "--workspace", help="Workspace root (default: current directory)")
    graph_p.add_argument("-m", "--model", help="Model name")
    graph_p.add_argument("--base-url", help="API base URL")
    graph_p.add_argument("--api-key", help="API key")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    _tolerant_stdio()
    args = _parse_args(argv)
    if getattr(args, "subcommand", None) == "dashboard":
        return _run_dashboard(args)
    if getattr(args, "subcommand", None) == "gate":
        return _run_gate(args)
    if getattr(args, "subcommand", None) == "graph":
        return _run_graph(args)

    try:
        config = Config.from_env(args.config, workspace=getattr(args, "workspace", None))
        _apply_cli_overrides(config, args)
        workspace = Workspace(
            config.workspace,
            allow_outside=config.allow_outside_workspace or config.permission_mode == "full_access",
        )
    except (OSError, ValueError) as exc:
        console.print(f"[red bold]Configuration error:[/] {exc}")
        return 2

    if args.doctor:
        return _doctor(config, workspace)
    if not config.api_key and config.provider == "openai":
        console.print("[red bold]No API key found.[/]")
        console.print(
            "Set CASTORCODER_API_KEY or OPENAI_API_KEY. For a local compatible "
            "server, a placeholder such as 'local' is usually sufficient."
        )
        return 1

    llm_cls = LiteLLM if config.provider == "litellm" else LLM
    llm = llm_cls(
        model=config.model,
        api_key=config.api_key or None,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        timeout=config.request_timeout,
        reasoning_effort=config.reasoning_effort,
    )

    from .index.embedder import make_embedder
    from .index.indexer import CodeIndex
    from .memory.store import MemoryStore

    try:
        embedder = make_embedder(
            config.embedding_model,
            api_key=config.api_key or None,
            base_url=config.base_url,
        )
        code_index = (
            CodeIndex(
                workspace,
                db_path=config.index_path or None,
                embedder=embedder,
                auto_build=config.auto_index,
                history=config.index_history,
                history_days=config.history_days,
                temporal=config.temporal_retrieval,
            )
            if config.index
            else None
        )
        memory_store = (
            MemoryStore(
                config.memory_path or workspace.root / ".castorcoder" / "memory.db",
                workspace=str(workspace.root),
                embedder=embedder,
            )
            if config.memory
            else None
        )
    except Exception as exc:
        console.print(f"[yellow bold]Storage notice:[/] Could not initialize local cache/memory storage ({exc}). Proceeding without persistent index.")
        code_index = None
        memory_store = None

    evolution_engine = None
    evolution_mode = args.evolution_mode or config.evolution_mode
    evolution_requested = (
        args.evolve or args.evolution_mode is not None or config.evolution
    )
    if evolution_requested and evolution_mode != "off":
        from .evolution import EvolutionEngine

        try:
            evolution_engine = EvolutionEngine(
                workspace.root,
                mode=evolution_mode,
                memory_store=memory_store,
                budget_chars=config.evolution_budget_chars,
            )
        except Exception as exc:
            console.print(
                f"[yellow bold]Evolution notice:[/] Could not initialize the "
                f"playbook ({exc}). Proceeding without self-evolution."
            )

    if args.rebuild_index and code_index is not None:
        stats = code_index.update(force=True)
        console.print(f"[green]Index rebuilt:[/] {stats.as_dict()}")

    mcp_manager = None
    extra_tools = []
    if args.mcp and config.mcp_servers:
        from .mcp import MCPManager

        mcp_manager = MCPManager(config.mcp_servers)
        try:
            extra_tools = mcp_manager.start()
        except Exception as exc:
            console.print(f"[red bold]MCP error:[/] {exc}")
            mcp_manager.close()
            return 2
        console.print(f"[green]MCP tools:[/] {len(extra_tools)}")

    trace_path = None
    if config.trace:
        traces_dir = workspace.root / ".castorcoder" / "traces"
        if not traces_dir.exists() and (workspace.root / ".castorcoder" / "traces").exists():
            traces_dir = workspace.root / ".castorcoder" / "traces"
        trace_path = traces_dir / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    try:
        agent = Agent(
            llm=llm,
            workspace=workspace,
            max_context_tokens=config.max_context_tokens,
            max_rounds=config.max_rounds,
            max_tool_output=config.max_tool_output,
            max_parallel_tools=config.max_parallel_tools,
            max_cost_usd=config.max_cost_usd,
            permission_mode=config.permission_mode,
            trace_path=trace_path,
            memory_store=memory_store,
            memory_inject=config.memory,
            memory_gate=config.memory_gate,
            auto_remember=config.memory and config.auto_remember,
            evolution_engine=evolution_engine,
            code_index=code_index,
            extra_tools=extra_tools,
            approval_callback=_make_approval() if args.approve else None,
            session_id=new_session_id(),
            compaction_mode=config.compaction_mode,
            journal=config.session_journal,
            trim_tool_outputs=config.trim_tool_outputs,
            trim_long_chars=config.trim_long_chars,
            max_consecutive_failures=config.max_consecutive_failures,
            usage_ledger=UsageLedger(),
            ask_callback=_make_ask() if config.ask_user else None,
            web_tools=config.web_tools,
            enable_ask_user=config.ask_user,
            superagent=config.superagent,
            autonomy_mode=config.autonomy_mode,
            autonomy_scope=config.autonomy_scope,
            autonomy_rules=config.autonomy_rules,
            background_jobs=config.background_jobs,
            job_wait_seconds=config.job_wait_seconds,
            isolate_work=config.isolate_work,
            worktree_prepare=config.worktree_prepare,
            max_open_work=config.max_open_work,
            max_running_jobs=config.max_running_jobs,
        )
    except Exception as exc:
        if mcp_manager is not None:
            mcp_manager.close()
        console.print(f"[red bold]Agent initialization error:[/] {exc}")
        return 2

    resume_target = _resume_target(args, workspace.root)
    if resume_target is _RESUME_MISSING:
        return 1
    if resume_target is _RESUME_CANCELLED:
        console.print("[dim]No session selected.[/dim]")
        return 0
    if resume_target and not _restore_session(
        agent,
        config,
        str(resume_target),
        override_model=not args.model,
        recap=not bool(args.prompt),
        defer_display=not bool(args.prompt),
    ):
        return 1

    # Attach the effective config so _run_once keeps its historical two-arg
    # call shape (library users and older tests patch it).
    agent.config = config

    try:
        if args.prompt:
            _run_once(agent, args.prompt)
            _save_agent_session(agent, config)
            return 0
        _repl(agent, config, trace_path)
        return 0
    finally:
        if mcp_manager is not None:
            mcp_manager.close()


def _run_dashboard(args) -> int:
    from .dashboard.server import start_dashboard

    ws = Path(args.workspace or Path.cwd()).resolve()
    server = start_dashboard(
        port=args.port,
        host=args.host,
        workspace_root=ws,
        server_root=ws,
        open_browser=args.open,
    )
    console.print(
        f"[bold green]CastorCoder Cockpit is running at http://{args.host}:{args.port}[/bold green] (Press Ctrl+C to stop)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Dashboard stopped.[/yellow]")
    finally:
        server.server_close()
    return 0


def _run_gate(args) -> int:
    from .evals.gate import ReleaseGate

    ws = Path(args.workspace or Path.cwd()).resolve()
    gate = ReleaseGate(repo_root=ws)
    console.print("[bold cyan]Running CastorCoder Production Release Gate...[/bold cyan]")
    gate_kwargs = {"save_report": True, "skip_tier2": args.skip_tier2}
    if getattr(args, "skip_tier3", False):
        gate_kwargs["skip_tier3"] = True
    if getattr(args, "live", False):
        gate_kwargs["live"] = True
    if getattr(args, "baseline", None):
        gate_kwargs["baseline"] = args.baseline
    if getattr(args, "tolerance", 0.02) != 0.02:
        gate_kwargs["tolerance"] = args.tolerance
    verdict = gate.evaluate(**gate_kwargs)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(verdict.as_dict(), indent=2), encoding="utf-8")
        console.print(f"[dim]Report written to {report_path}[/dim]")
    color = "green" if verdict.passed else "red"
    status_text = "SHIP" if verdict.passed else "REJECT"
    console.print(f"[{color} bold]Gate Verdict: {status_text}[/{color} bold]")
    return 0 if verdict.passed else 1


def _workspace_changed_files(root: Path) -> list[str]:
    """Return tracked/untracked paths reported by ``git status`` safely.

    Used by ``castorcoder graph review`` so it can review changes that already
    exist in the workspace, not only edits made by a freshly created Agent.
    """

    import subprocess

    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []
    paths: list[str] = []
    for line in proc.stdout.splitlines():
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path:
            paths.append(path)
    return paths


def _run_graph(args) -> int:
    from .config import Config
    from .graph.workflows import create_code_fix_workflow, create_review_workflow
    from .llm import LLM, LiteLLM

    config = Config.from_env()
    if args.model:
        config.model = args.model
    if args.base_url:
        config.base_url = args.base_url
    if args.api_key:
        config.api_key = args.api_key
    if not config.api_key and config.provider == "openai":
        console.print("[red bold]No API key found.[/] Set CASTORCODER_API_KEY or OPENAI_API_KEY.")
        return 1

    llm_cls = LiteLLM if config.provider == "litellm" else LLM
    llm = llm_cls(
        model=config.model,
        api_key=config.api_key or None,
        base_url=config.base_url,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning_effort=config.reasoning_effort,
    )
    ws = Workspace(args.workspace or Path.cwd())
    from .agent import Agent
    from .index.indexer import CodeIndex

    agent = Agent(
        llm=llm,
        workspace=ws,
        permission_mode=config.permission_mode,
        max_rounds=config.max_rounds,
        code_index=CodeIndex(ws),
    )

    if args.workflow == "fix":
        wf = create_code_fix_workflow(agent)
        console.print(f"[bold cyan]Running CodeFixWorkflow with task:[/] {args.prompt}")
        final_state = wf.run({"task": args.prompt})
        console.print(f"[green bold]Workflow complete.[/] Verified: {final_state.get('verified')}")
        report = final_state.get("final_report")
        if report:
            console.print(Panel(str(report)[:2000], title="Workflow Report"))
    elif args.workflow == "review":
        wf = create_review_workflow(agent)
        console.print(f"[bold cyan]Running CodeReviewWorkflow with task:[/] {args.prompt}")
        final_state = wf.run(
            {
                "objective": args.prompt,
                "changed_files": _workspace_changed_files(ws.root),
            }
        )
        console.print(f"[green bold]Workflow complete.[/] Verdict: {final_state.get('verdict')}")
        summary = final_state.get("summary")
        if summary:
            console.print(Panel(str(summary)[:2000], title="Review Summary"))
    return 0


def _apply_cli_overrides(config: Config, args) -> None:
    for name in ("model", "base_url", "api_key", "workspace", "permission_mode"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(config, name, value)
    if args.max_cost is not None:
        config.max_cost_usd = args.max_cost
    if getattr(args, "max_rounds", None) is not None:
        config.max_rounds = args.max_rounds
    if getattr(args, "no_superagent", False):
        config.superagent = False
    if getattr(args, "no_background_jobs", False):
        config.background_jobs = False
    if getattr(args, "no_isolate", False):
        config.isolate_work = False
    if getattr(args, "worktree_prepare", None):
        config.worktree_prepare = args.worktree_prepare
    if getattr(args, "auto_wake", False):
        config.auto_wake = True
    if getattr(args, "autonomy", None):
        config.autonomy_mode = args.autonomy
    if getattr(args, "work_scope", None):
        config.autonomy_scope = args.work_scope
    if args.trace:
        config.trace = True
    if getattr(args, "no_trace", False):
        config.trace = False
    if getattr(args, "no_index", False):
        config.index = False
    if getattr(args, "no_memory", False):
        config.memory = False
    if getattr(args, "no_web", False):
        config.web_tools = False
    if getattr(args, "no_ask", False):
        config.ask_user = False
    if getattr(args, "no_trim", False):
        config.trim_tool_outputs = False
    if getattr(args, "no_save", False):
        config.auto_save = False
    if getattr(args, "reasoning", None):
        config.reasoning_mode = args.reasoning
    if getattr(args, "reasoning_chars", None) is not None:
        config.reasoning_chars = args.reasoning_chars
    if getattr(args, "effort", None):
        config.reasoning_effort = args.effort
    config.validate()


_RESUME_MISSING = object()
_RESUME_CANCELLED = object()


def _workspace_sessions(
    agent: Agent, *, show_all: bool = False, limit: int = 20
) -> list[dict]:
    """Saved sessions for this workspace (or every workspace), newest first."""

    try:
        return list_sessions(
            limit=limit,
            workspace=None if show_all else agent.workspace.root,
        )
    except TypeError:  # test doubles with the old zero-argument signature
        return list_sessions()


def _resume_target(args, workspace: Path) -> str | None | object:
    """Resolve --continue / --resume to a session id (or report none)."""

    if getattr(args, "continue_session", False):
        recent = latest_session(workspace)
        if not recent:
            console.print("[red]No saved session for this workspace yet.[/red]")
            return _RESUME_MISSING
        return str(recent["id"])
    if not getattr(args, "resume", None):
        return None
    if args.resume == "__pick__":
        return _pick_resume_target(workspace)
    if args.resume != "latest":
        return str(args.resume)
    recent = latest_session(workspace)
    if not recent:
        # An explicit --resume latest may still mean "whatever exists".
        recent = latest_session(None)
    if not recent:
        console.print("[red]No saved sessions found to resume.[/red]")
        return _RESUME_MISSING
    return str(recent["id"])


def _pick_resume_target(workspace: Path) -> str | object:
    """Interactive picker for a bare ``--resume``; latest when not a terminal."""

    try:
        sessions = list_sessions(limit=50, workspace=workspace)
    except TypeError:  # test doubles with the old zero-argument signature
        sessions = list_sessions()
    show_all = False
    if not sessions:
        try:
            sessions = list_sessions(limit=50)
        except TypeError:
            sessions = list_sessions()
        show_all = True
    if not sessions:
        console.print("[red]No saved sessions found to resume.[/red]")
        return _RESUME_MISSING
    if not sys.stdin.isatty():
        return str(sessions[0]["id"])
    chosen = pick_session(
        sessions,
        console=console,
        title="Resume a conversation",
        show_workspace=show_all,
    )
    if chosen is None:
        return _RESUME_CANCELLED
    return str(chosen["id"])


def _tree_for_session(data: dict, messages: list[dict]) -> SessionTree:
    """Load the branch tree, falling back to a linear one for old files."""

    raw = data.get("tree") if isinstance(data, dict) else None
    tree = SessionTree.from_dict(raw) if isinstance(raw, dict) else SessionTree()
    if tree.empty:
        return SessionTree.from_messages(messages)
    if tree.current is None:
        # A tree without a selected node cannot drive the live conversation.
        return SessionTree.from_messages(messages)
    snapshot = tree.messages_for(tree.current)
    if snapshot != messages:
        # The flat list is canonical: it includes a compaction performed after
        # the turn snapshot was written.  Materialise descendants so old
        # branches keep their original content.
        tree.replace_current(messages)
    return tree


def _restore_session(
    agent: Agent,
    config: Config,
    session_id: str,
    *,
    override_model: bool = True,
    recap: bool = True,
    defer_display: bool = False,
) -> bool:
    """Load a saved conversation into ``agent`` and show what was restored.

    ``defer_display`` lets the startup path print its welcome banner first and
    replay the history afterwards, without changing the interactive ``/resume``
    behaviour.
    """

    data = load_session_data(session_id)
    journal = load_journal(session_id)
    saved_messages = list(data.get("messages") or []) if data else []
    journal_messages = list(journal.get("messages") or []) if journal else []
    use_journal = bool(journal) and (
        not data
        or len(journal_messages) > len(saved_messages)
        or float(journal.get("saved_at_ts") or 0)
        > float(data.get("saved_at_ts") or 0)
    )
    if not data and not journal:
        console.print(f"[red]Session '{session_id}' not found.[/red]")
        return False

    if use_journal:
        # A killed run left a checkpoint.  Repair any tool call whose result
        # never arrived before the next model request sees the history.
        source = journal
        metadata = journal.get("metadata") if isinstance(journal.get("metadata"), dict) else {}
        agent.messages = repair_interrupted_messages(journal_messages)
        tree_data = data.get("tree") if isinstance(data, dict) else None
        agent.session_tree = _tree_for_session(
            {"tree": tree_data} if tree_data else {}, agent.messages
        )
        recovered_run = str(metadata.get("status") or "interrupted") != "complete"
    else:
        source = data
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        loaded = load_session(session_id)
        agent.messages = list(loaded[0]) if loaded else saved_messages
        agent.session_tree = _tree_for_session(data, agent.messages)
        recovered_run = False

    agent.session_id = str(source.get("id") or session_id)
    agent._interrupted_turn = False
    agent.context.reset_summary()
    if isinstance(metadata.get("tasks"), list):
        agent.task_board.load(metadata["tasks"])
    loaded_model = source.get("model")
    if override_model and isinstance(loaded_model, str) and loaded_model:
        agent.llm.model = config.model = loaded_model
    turns = sum(1 for message in agent.messages if message.get("role") == "user")
    origin = metadata.get("workspace")
    mark_last_session(agent.workspace.root, agent.session_id)
    if recovered_run:
        agent.note_recovery(INTERRUPTED_NOTE)
    interrupted = (
        agent.prepare_recovery("conversation resumed") if agent.superagent else 0
    )

    def show_restored() -> None:
        console.print(
            f"[green]Resumed[/green] [cyan]{agent.session_id}[/cyan] "
            f"[dim]({turns} turn(s), {len(agent.messages)} messages, "
            f"model {agent.llm.model})[/dim]"
        )
        if recovered_run:
            console.print(
                "[yellow]Recovered an interrupted run:[/yellow] the prompt, "
                "tool calls and results written before the interruption were "
                "kept. Continue with a new message; the model is told to "
                "inspect the workspace before repeating an action."
            )
        if isinstance(origin, str) and origin.strip():
            current = str(agent.workspace.root)
            if os.path.normcase(os.path.normpath(origin)) != os.path.normcase(
                os.path.normpath(current)
            ):
                console.print(
                    f"[yellow]Note:[/] this conversation came from [dim]{origin}[/dim]; "
                    f"tools still run in [dim]{current}[/dim]."
                )
        if agent.superagent:
            if interrupted:
                console.print(
                    f"[yellow]Recovery:[/yellow] {interrupted} work item(s) were marked "
                    "interrupted; the next turn checks the workspace before repeating action."
                )
            summary = agent.work_board.summary() if agent.work_board else None
            if summary and summary["total"]:
                console.print(
                    f"[dim]Work board: {summary['open']} open, "
                    f"{summary['needs_person']} need a person. Run /work.[/dim]"
                )
        if recap:
            _print_transcript(agent)

    if defer_display:
        agent._deferred_resume = show_restored
    else:
        show_restored()
    return True


def _message_content(message: dict) -> str:
    """Return displayable text from an OpenAI-style message."""

    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def _transcript_slice(messages: list[dict], turns: int | None) -> list[dict]:
    """Last ``turns`` user turns, including their tool/assistant replies."""

    if not turns or turns <= 0:
        return messages
    user_indexes = [
        index for index, message in enumerate(messages) if message.get("role") == "user"
    ]
    if len(user_indexes) <= turns:
        return messages
    return messages[user_indexes[-turns] :]


def _print_transcript(agent: Agent, *, turns: int | None = None) -> None:
    """Replay the restored conversation in full, not a compressed recap.

    Claude Code shows the conversation again when you resume it.  The previous
    implementation printed four messages truncated to 140 characters, which
    made a long session look as if most of its context had disappeared.  This
    renders every user/assistant message with Markdown, and keeps tool calls
    visible as compact receipts (arguments and a short result preview).
    """

    messages = _transcript_slice(list(agent.messages), turns)
    if not messages:
        return

    call_names: dict[str, str] = {}

    console.print()
    console.print(
        Rule(
            "[dim]restored conversation[/dim]"
            + (f" [dim](last {turns} turns)[/dim]" if turns else ""),
            style="dim",
        )
    )
    for message in messages:
        role = message.get("role")
        if role == "user":
            text = _message_content(message).strip()
            if not text or text.startswith("[harness note]"):
                continue
            console.print()
            console.print(Text("You", style="bold cyan"))
            console.print(Markdown(text))
            continue
        if role == "assistant":
            text = _message_content(message).strip()
            calls = message.get("tool_calls") or []
            if text:
                console.print()
                console.print(Text("CastorCoder", style="bold #c084fc"))
                console.print(Markdown(text))
            for call in calls:
                function = call.get("function") if isinstance(call, dict) else {}
                function = function if isinstance(function, dict) else {}
                name = str(function.get("name") or "tool")
                arguments = str(function.get("arguments") or "")
                call_id = str(call.get("id") or "")
                call_names[call_id] = name
                console.print(
                    Text(
                        f"  -> {name} {_brief_argument_text(arguments)}",
                        style="dim cyan",
                    ),
                    highlight=False,
                )
            continue
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            name = call_names.get(call_id, "tool")
            preview = _preview_tool_output(_message_content(message).strip())
            if preview:
                console.print(Text(f"  <- {name}: {preview}", style="dim"))
    console.print()
    console.print(Rule("[dim]end of history[/dim]", style="dim"))


def _brief_argument_text(arguments: str, limit: int = 120) -> str:
    text = " ".join(arguments.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _preview_tool_output(text: str, limit: int = 400) -> str:
    text = " ".join(text.split())
    if not text:
        return ""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _save_agent_session(agent: Agent, config: Config, *, force: bool = False) -> str | None:
    """Persist the conversation after every turn, not only on /save."""

    if not config.auto_save and not force:
        return None
    if not any(message.get("role") == "user" for message in agent.messages):
        return None
    metadata = {
        "workspace": str(agent.workspace.root),
        "permission_mode": config.permission_mode,
        "tasks": agent.task_board.snapshot(),
        "receipt": agent.last_receipt.as_dict() if agent.last_receipt else None,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    previous_id = agent.session_id
    session_id = save_session(
        agent.messages,
        agent.llm.model,
        session_id=agent.session_id or new_session_id(),
        metadata=metadata,
        tree=agent.session_tree.to_dict() if agent.session_tree else None,
    )
    agent.session_id = session_id
    mark_last_session(agent.workspace.root, session_id)
    # The journal only exists to bridge a crash between the live turn and the
    # next save; once the session is on disk it is redundant.  Keep it when
    # the save failed, so the partial turn is still recoverable.
    if load_session_data(session_id) is not None:
        for stale_id in {previous_id, session_id}:
            if stale_id:
                with contextlib.suppress(Exception):
                    clear_journal(stale_id)
    return session_id


def _doctor(config: Config, workspace: Workspace) -> int:
    from .skills import SkillCatalog
    from .tools import create_tools

    catalog = SkillCatalog(workspace)
    tools = create_tools(
        workspace,
        skill_catalog=catalog,
        web=config.web_tools,
        ask_user=config.ask_user,
    )
    extra = (1 if config.index else 0) + (2 if config.memory else 0)
    if config.superagent:
        extra += 1
        if config.background_jobs:
            extra += 1
    retention = "forever" if config.history_days == 0 else f"{config.history_days}d"
    rows = [
        f"Version: {__version__}",
        f"Python: {sys.version.split()[0]}",
        f"Workspace: {workspace.root}",
        f"Provider/model: {config.provider} / {config.model}",
        f"API key: {'configured' if config.api_key else 'missing'}",
        f"Permission mode: {config.permission_mode}",
        f"Tools: {len(tools) + extra}",
        f"Skills: {len(catalog.list())}",
        f"Code index: {'enabled' if config.index else 'disabled'} "
        f"({config.embedding_model})",
        f"Temporal retrieval: {'on' if config.temporal_retrieval else 'off'} "
        f"(history: {'on' if config.index_history else 'off'}, "
        f"retention: {retention})",
        f"Memory: {'enabled' if config.memory else 'disabled'}",
        (
            f"Self-evolution: enabled ({config.evolution_mode})"
            if config.evolution
            else "Self-evolution: disabled"
        ),
        f"Web tools: {'enabled' if config.web_tools else 'disabled'}",
        f"Ask user: {'enabled' if config.ask_user else 'disabled'}",
        f"Reasoning display: {config.reasoning_mode}",
        f"Thinking effort: {config.reasoning_effort}",
        f"Auto-save: {'on' if config.auto_save else 'off'}",
        f"SuperAgent harness: {'on' if config.superagent else 'off'}",
        f"Autonomy: {config.autonomy_mode} (scope {config.autonomy_scope}, "
        f"{len(config.autonomy_rules)} rule(s))",
        f"Work isolation: {'git worktree' if config.isolate_work else 'shared'}",
        f"Background jobs: {'on' if config.background_jobs else 'off'}",
        f"MCP servers: {len(config.mcp_servers)}",
    ]
    console.print(Panel("\n".join(rows), title="CastorCoder Doctor", border_style="green"))
    return 0 if config.api_key or config.provider == "litellm" else 1


_ACTIVE_RENDERER: list = []


def _normalise_command(text: str) -> str:
    """Accept ``／compact`` from a Chinese IME and ``/Compact`` as commands.

    Only the leading verb is lower-cased; the argument (a search query, a
    session id, a model name) keeps its original case.
    """

    command = text.strip()
    if command[:1] in {"／", "⁄"}:
        command = "/" + command[1:].lstrip()
    if command.startswith("/"):
        head, separator, rest = command.partition(" ")
        command = head.lower() + separator + rest
    return command


def _make_renderer(config: Config) -> LiveRenderer:
    return LiveRenderer(
        console,
        reasoning=config.reasoning_mode,
        reasoning_chars=config.reasoning_chars,
    )


def _run_once(agent: Agent, prompt: str, config: Config | None = None):
    """Run one prompt with the live renderer. Returns the AgentResult."""

    config = config or getattr(agent, "config", None) or Config(workspace=str(agent.workspace.root))
    renderer = _make_renderer(config)
    _ACTIVE_RENDERER.append(renderer)
    renderer.begin()
    result = None
    try:
        run_kwargs = {
            "on_token": renderer.on_token,
            "on_event": renderer.on_event,
            "on_reasoning": renderer.on_reasoning,
        }
        if config.auto_wake:
            result = agent.run_until_idle(
                prompt, max_wakeups=config.max_wakeups, **run_kwargs
            )
        else:
            result = agent.run(prompt, **run_kwargs)
    finally:
        streamed = renderer.finish(result)
        if _ACTIVE_RENDERER and _ACTIVE_RENDERER[-1] is renderer:
            _ACTIVE_RENDERER.pop()
    if result is not None and not streamed and result.output:
        console.print(Markdown(result.output))
    return result


def _repl(agent: Agent, config: Config, trace_path: Path | None) -> None:
    _print_banner(agent, config, trace_path)
    deferred = getattr(agent, "_deferred_resume", None)
    if deferred is not None:
        agent._deferred_resume = None
        deferred()

    history: FileHistory | InMemoryHistory
    from .paths import home as castorcoder_home

    history_path = castorcoder_home() / "history"
    try:
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "ab"):
            pass
        history = SafeFileHistory(str(history_path))
    except OSError:
        try:
            fallback_history = agent.workspace.root / ".castorcoder" / "history"
            fallback_history.parent.mkdir(parents=True, exist_ok=True)
            with open(fallback_history, "ab"):
                pass
            history = SafeFileHistory(str(fallback_history))
        except OSError:
            history = InMemoryHistory()
    bindings = KeyBindings()

    @bindings.add("enter")
    def _submit(event):
        # Ignore empty Enter: accepting it would leave an empty frame in the
        # scrollback and make the conversation look like it skipped a turn.
        if event.current_buffer.text.strip():
            event.current_buffer.validate_and_handle()

    @bindings.add("escape", "enter")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    try:
        session = _make_prompt_session(history, bindings)
    except NoConsoleScreenBufferError:
        # prompt_toolkit can raise while building the Win32 output object.  The
        # prompt call below then reports the friendly fallback message.
        session = None

    while True:
        try:
            if session is not None:
                user_input = session.prompt(_INPUT_MESSAGE).strip()
            else:
                user_input = pt_prompt(
                    "You > ", history=history, multiline=True,
                    key_bindings=bindings, prompt_continuation="...  ",
                ).strip()
        except NoConsoleScreenBufferError:
            console.print(
                "[red]This terminal cannot host the interactive prompt. "
                "Use [bold]-p \"prompt\"[/bold] for one-shot mode, or run in Windows Terminal.[/red]"
            )
            break
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break
        if not user_input:
            continue
        user_input = _normalise_command(user_input)
        if user_input.lower() in {"quit", "exit", "/quit", "/exit"}:
            break
        if user_input.startswith("/"):
            try:
                handled = _handle_command(user_input, agent, config, trace_path)
            except Exception as exc:  # a broken command must not kill the REPL
                console.print(f"[red]Command failed: {type(exc).__name__}: {exc}[/red]")
                continue
            if handled:
                continue

        # Keep the submitted prompt visually separate from the answer.
        console.print()
        renderer = _make_renderer(config)
        _ACTIVE_RENDERER.append(renderer)
        renderer.begin()
        result = None
        try:
            result = agent.run(
                user_input,
                on_token=renderer.on_token,
                on_event=renderer.on_event,
                on_reasoning=renderer.on_reasoning,
            )
        except KeyboardInterrupt:
            agent.cancel()
            console.print("\n[yellow]Interrupted.[/yellow]")
        except Exception as exc:
            console.print(f"\n[red]Error: {type(exc).__name__}: {exc}[/red]")
        finally:
            streamed = renderer.finish(result)
            if _ACTIVE_RENDERER and _ACTIVE_RENDERER[-1] is renderer:
                _ACTIVE_RENDERER.pop()
        if result is not None and not streamed and result.output:
            console.print(Markdown(result.output))
        if (
            result is not None
            and config.auto_wake
            and agent.job_manager is not None
        ):
            for _ in range(config.max_wakeups):
                pending = agent.job_manager.pending_completed()
                if not pending:
                    break
                console.print(
                    "[dim]Background work finished; continuing automatically...[/dim]"
                )
                try:
                    result = agent.run(agent.wake_prompt(pending))
                except Exception as exc:
                    console.print(
                        f"[red]Auto-wake failed: {type(exc).__name__}: {exc}[/red]"
                    )
                    break
                if result.output:
                    console.print(Markdown(result.output))
        if result is not None:
            _save_agent_session(agent, config)

    session_id = _save_agent_session(agent, config)
    if session_id:
        console.print(f"[dim]Resume this conversation: castorcoder -c  (session {session_id})[/dim]")


def _handle_command(command: str, agent: Agent, config: Config, trace_path: Path | None) -> bool:
    if command == "/help":
        _show_help()
    elif command == "/reset":
        agent.reset()
        console.print("[yellow]Conversation, tasks, and change journal reset.[/yellow]")
    elif command in {"/new", "/new-session"}:
        _save_agent_session(agent, config, force=True)
        agent.reset()
        agent.session_id = new_session_id()
        console.print(
            f"[green]Started a new session:[/] [cyan]{agent.session_id}[/cyan] "
            "(the previous one was saved)"
        )
    elif command == "/session":
        receipt = agent.last_receipt
        turns = sum(1 for message in agent.messages if message.get("role") == "user")
        line = (
            f"Session: [cyan]{agent.session_id}[/cyan] | {turns} user turn(s) | "
            f"{len(agent.messages)} messages | model [cyan]{agent.llm.model}[/cyan]"
        )
        if receipt:
            line += f"\nLast turn: {receipt.line()}"
        console.print(line)
    elif command == "/status":
        console.print(_status_table(agent))
    elif command in {"/cost", "/usage"}:
        ledger = UsageLedger()
        summary = ledger.summary()
        console.print(
            f"[bold]This process:[/] {agent.last_receipt.line() if agent.last_receipt else 'no runs yet'}"
        )
        console.print(
            f"[bold]Recent ledger:[/] {summary['runs']} run(s), "
            f"{summary['prompt_tokens']:,} in / {summary['completion_tokens']:,} out, "
            f"${summary['cost_usd']:.4f} est, {summary['tool_calls']} tool call(s)"
        )
        console.print(f"[dim]{ledger.path}[/dim]")
    elif command == "/tokens":
        receipt = agent.last_receipt
        if receipt is not None:
            console.print(receipt.line())
        else:
            prompt_tokens = agent.llm.total_prompt_tokens
            completion_tokens = agent.llm.total_completion_tokens
            line = f"Tokens: {prompt_tokens} prompt + {completion_tokens} completion"
            if agent.llm.estimated_cost is not None:
                line += f" (~${agent.llm.estimated_cost:.4f})"
            console.print(line)
    elif command == "/model" or command.startswith("/model "):
        name = command[7:].strip() if command.startswith("/model ") else ""
        if name:
            agent.llm.model = config.model = name
            console.print(f"Switched to [cyan]{name}[/cyan]")
        else:
            console.print(f"Current model: [cyan]{agent.llm.model}[/cyan]")
    elif command == "/reasoning" or command.startswith("/reasoning "):
        mode = command[11:].strip() if command.startswith("/reasoning ") else ""
        if mode in {"brief", "full", "off"}:
            config.reasoning_mode = mode
            console.print(f"Reasoning display: [cyan]{mode}[/cyan]")
        elif mode:
            console.print(Text("Usage: /reasoning [brief|full|off]", style="yellow"))
        else:
            console.print(
                f"Reasoning display: [cyan]{config.reasoning_mode}[/cyan] "
                f"({config.reasoning_chars} chars in brief mode)"
            )
    elif command == "/effort" or command.startswith("/effort "):
        _command_effort(command, agent, config)
    elif command in {"/compact-mode", "/compaction"} or command.startswith(
        ("/compact-mode ", "/compaction ")
    ):
        head = command.split(" ", 1)[0]
        argument = command[len(head) :].strip().lower()
        if argument in {"static", "dynamic"}:
            config.compaction_mode = argument
            agent.context.set_mode(argument)
            console.print(
                f"[green]Context compaction:[/green] [cyan]{argument}[/cyan]\n"
                f"[dim]{agent.context.describe()}[/dim]\n"
                "[dim]Applies to this process; set compaction_mode in "
                ".castorcoder/config.toml to keep it across restarts.[/dim]"
            )
        elif argument:
            console.print(
                Text(
                    "Usage: /compact-mode [static|dynamic]",
                    style="yellow",
                )
            )
        else:
            console.print(
                f"Context compaction: [cyan]{agent.context.mode}[/cyan]\n"
                f"[dim]{agent.context.describe()}[/dim]"
            )
    elif command == "/compact" or command.startswith("/compact "):
        argument = command[len("/compact") :].strip()
        keep_recent = 4
        if argument:
            if argument.isdigit() and 2 <= int(argument) <= 40:
                keep_recent = int(argument)
            else:
                console.print(Text("Usage: /compact [messages-to-keep, 2-40]", style="yellow"))
                return True
        if len(agent.messages) <= 2:
            console.print(
                f"[dim]Conversation is too short to compact "
                f"({len(agent.messages)} message(s)).[/dim]"
            )
            return True
        before_messages = len(agent.messages)
        before = estimate_tokens(agent.messages)
        # Summarisation streams a model response, so acknowledge the command
        # before the (possibly slow) call instead of looking frozen.
        console.print(
            f"[dim]Compacting {before_messages} messages (~{before:,} tokens, "
            f"keeping the last {keep_recent}, mode {agent.context.mode})...[/dim]"
        )
        try:
            compressed = agent.context.force_compress(
                agent.messages, agent.llm, keep_recent=keep_recent
            )
        except Exception as exc:
            console.print(f"[red]Compaction failed: {type(exc).__name__}: {exc}[/red]")
            return True
        after = estimate_tokens(agent.messages)
        after_messages = len(agent.messages)
        if compressed:
            # Keep the tree consistent: the current node becomes a compacted
            # full snapshot, while older branches keep their original detail.
            agent.session_tree.replace_current(agent.messages)
        if compressed and after < before:
            saved = 100 * (before - after) // before
            console.print(
                f"[bold green]Compacted:[/bold green] {before_messages} -> "
                f"{after_messages} messages, ~{before:,} -> ~{after:,} tokens "
                f"([green]{saved}% smaller[/green])."
            )
            if agent.session_id:
                _save_agent_session(agent, config)
        elif compressed:
            console.print(
                f"[green]Compacted to {after_messages} messages "
                f"(~{after:,} estimated tokens).[/green]"
            )
        else:
            console.print(
                f"[dim]Nothing to compact: no summarisable history and no "
                f"oversized tool output (~{after:,} tokens).[/dim]"
            )
    elif command == "/save" or command.startswith("/save "):
        custom_id = command[6:].strip() if command.startswith("/save ") else agent.session_id
        previous_id = agent.session_id
        metadata = {
            "workspace": str(agent.workspace.root),
            "permission_mode": config.permission_mode,
            "tasks": agent.task_board.snapshot(),
            "receipt": agent.last_receipt.as_dict() if agent.last_receipt else None,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        sid = save_session(
            agent.messages,
            agent.llm.model,
            session_id=custom_id,
            metadata=metadata,
            tree=agent.session_tree.to_dict() if agent.session_tree else None,
        )
        agent.session_id = sid
        mark_last_session(agent.workspace.root, sid)
        if load_session_data(sid) is not None:
            for stale_id in {previous_id, sid}:
                if stale_id:
                    with contextlib.suppress(Exception):
                        clear_journal(stale_id)
        console.print(f"[green]Session saved: {sid}[/green]\nResume: castorcoder -r {sid}")
    elif command == "/resume" or command.startswith("/resume "):
        _command_resume(command, agent, config)
    elif command == "/tree":
        _command_tree(agent)
    elif command == "/rewind" or command.startswith("/rewind "):
        _command_rewind(command, agent, config)
    elif command == "/transcript" or command.startswith("/transcript "):
        argument = command[len("/transcript") :].strip()
        turns = int(argument) if argument.isdigit() and int(argument) > 0 else None
        _print_transcript(agent, turns=turns)
    elif command in {"/sessions", "/sessions --all"}:
        _command_sessions(command, agent)
    elif command == "/diff":
        paths = agent.change_tracker.paths()
        console.print("\n".join(paths) if paths else "[dim]No files changed this session.[/dim]")
    elif command == "/undo":
        restored = agent.undo()
        console.print(
            f"[green]Restored {len(restored)} file(s).[/green]"
            if restored else "[dim]Nothing to undo.[/dim]"
        )
    elif command == "/index" or command.startswith("/index "):
        if agent.code_index is None:
            console.print("[yellow]Code index is disabled (--no-index).[/yellow]")
        else:
            stats = agent.code_index.update(force="--force" in command)
            console.print(f"[green]Index updated:[/green] {stats.as_dict()}")
    elif command.startswith("/search "):
        query, as_of = _split_search_arguments(command[8:])
        if agent.code_index is None:
            console.print("[yellow]Code index is disabled (--no-index).[/yellow]")
        elif not query:
            console.print(
                Text("Usage: /search <query> [--as-of <date>]", style="yellow")
            )
        else:
            from .index.retriever import render_hits
            from .index.temporal import describe_context, resolve_context

            try:
                context = resolve_context(query, as_of=as_of)
                hits = agent.code_index.search(query, k=8, as_of=as_of)
            except ValueError as exc:
                console.print(Text(f"Invalid --as-of value: {exc}", style="yellow"))
            else:
                if context.explicit:
                    console.print(Text(f"[temporal] {describe_context(context)}", style="dim"))
                if as_of and not any(hit.chunk.historical for hit in hits):
                    console.print(
                        Text(
                            "No archived revision matched; history may be disabled or "
                            "pruned. See index_history / history_days.",
                            style="dim",
                        )
                    )
                console.print(Text(render_hits(hits)))
    elif command == "/memory" or command.startswith("/memory "):
        _handle_memory(command, agent)
    elif command == "/evolve" or command.startswith("/evolve "):
        _handle_evolution(command, agent)
    elif command == "/tools":
        table = Table(
            box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
        )
        table.add_column("TOOL", style="cyan", no_wrap=True)
        table.add_column("RISK", no_wrap=True)
        table.add_column("DESCRIPTION", style="dim", overflow="fold", ratio=1)
        for tool in agent.tools:
            risk = str(getattr(tool, "risk", ""))
            table.add_row(
                Text(tool.name),
                Text(risk, style=_RISK_STYLES.get(risk, "")),
                Text(tool.description),
            )
        console.print(table)
    elif command == "/skills":
        console.print(Text(agent.skill_catalog.prompt_catalog()))
    elif command == "/tasks":
        console.print(agent.task_board.render())
    elif command == "/work" or command.startswith("/work "):
        _command_work(command, agent)
    elif command == "/autonomy" or command.startswith("/autonomy "):
        _command_autonomy(command, agent, config)
    elif command == "/jobs" or command.startswith("/jobs "):
        _command_jobs(command, agent)
    elif command == "/health":
        _command_health(agent)
    elif command == "/rounds" or command.startswith("/rounds "):
        argument = command[8:].strip() if command.startswith("/rounds ") else ""
        if argument:
            if argument.isdigit() and 1 <= int(argument) <= 2_000:
                config.max_rounds = agent.max_rounds = int(argument)
                console.print(
                    f"Round limit set to [cyan]{config.max_rounds}[/cyan] "
                    "(applies from the next turn)."
                )
            else:
                console.print(Text("Usage: /rounds [1-2000]", style="yellow"))
        else:
            used = agent.last_receipt.rounds if agent.last_receipt else 0
            console.print(
                f"Round limit: [cyan]{agent.max_rounds}[/cyan] | "
                f"last turn used {used} round(s)"
            )
    elif command == "/dashboard" or command.startswith("/dashboard "):
        argument = command[11:].strip() if command.startswith("/dashboard ") else ""
        port = 7777
        if argument:
            if argument.isdigit() and 1 <= int(argument) <= 65_535:
                port = int(argument)
            else:
                console.print(Text("Usage: /dashboard [port]", style="yellow"))
                return True
        try:
            url = _start_dashboard_background(
                port, agent.workspace.root, open_browser=console.is_terminal
            )
        except OSError as exc:
            console.print(f"[red]Dashboard could not bind port {port}:[/] {exc}")
            console.print("[dim]Try /dashboard <port> with a free port.[/dim]")
        else:
            console.print(
                f"[bold green]Cockpit:[/] {url} "
                "[dim](trace waterfall, memory, sessions, usage, release gate)[/dim]"
            )
    elif command == "/trace":
        if trace_path:
            console.print(str(trace_path))
            console.print("[dim]Inspect every run in the cockpit: /dashboard[/dim]")
        else:
            console.print("Trace is disabled (--no-trace).")
    elif command == "/gate":
        from .evals.gate import ReleaseGate

        gate = ReleaseGate(repo_root=agent.workspace.root)
        console.print("[cyan]Running production release gate...[/cyan]")
        verdict = gate.evaluate(save_report=True)
        color = "green" if verdict.passed else "red"
        status_text = "SHIP" if verdict.passed else "REJECT"
        console.print(f"Release gate verdict: [{color} bold]{status_text}[/{color} bold]")
    elif command == "/config":
        console.print(
            Panel(
                JSON(json.dumps(config.public_dict(), ensure_ascii=False, default=str)),
                title="Effective configuration",
                border_style="dim",
            )
        )
    else:
        return False
    return True


def _effort_table(config: Config) -> Table:
    table = Table(
        box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
    )
    table.add_column("LEVEL", style="cyan", no_wrap=True)
    table.add_column("EFFECT", overflow="fold", ratio=1)
    for level in EFFORT_LEVELS:
        marker = "* " if level == config.reasoning_effort else "  "
        table.add_row(Text(marker + level), Text(EFFORT_SUMMARY[level]))
    return table


def _command_effort(command: str, agent: Agent, config: Config) -> None:
    """``/effort`` without a value opens the picker; a value is applied live."""

    argument = command[len("/effort") :].strip()
    if not argument:
        chosen = pick_effort(config.reasoning_effort, console=console) if sys.stdin.isatty() else None
        if not chosen:
            console.print(_effort_table(config))
            note = getattr(agent.llm, "reasoning_note", "")
            line = f"Current thinking effort: [cyan]{config.reasoning_effort}[/cyan]"
            if note:
                line += f" [yellow]({note})[/yellow]"
            console.print(line)
            console.print(
                Text("Usage: /effort [auto|off|low|medium|high|max]", style="dim")
            )
            console.print(
                Text(
                    "OpenAI-compatible APIs receive reasoning_effort; Claude "
                    "receives thinking.budget_tokens.",
                    style="dim",
                )
            )
            return
        argument = chosen
    level = canonical_effort(argument)
    if level is None:
        console.print(
            Text("Usage: /effort [auto|off|low|medium|high|max]", style="yellow")
        )
        return
    config.reasoning_effort = level
    setter = getattr(agent.llm, "set_reasoning_effort", None)
    if callable(setter):
        setter(level)
    console.print(
        f"Thinking effort: [cyan]{level}[/cyan] "
        f"[dim]({EFFORT_SUMMARY[level]}; applies from the next turn)[/dim]"
    )


_RISK_STYLES = {
    "read": "green",
    "write": "yellow",
    "execute": "red",
    "delegate": "magenta",
}


_STAGE_STYLES = {
    "awaiting_answer": "bold yellow",
    "awaiting_review": "yellow",
    "blocked": "bold red",
    "failed": "bold red",
    "interrupted": "yellow",
    "working": "cyan",
    "queued": "dim cyan",
    "idle": "dim",
    "observed": "dim magenta",
    "done": "green",
    "stopped": "dim red",
}


def _command_work(command: str, agent: Agent) -> None:
    """Inspect and answer the super-agent work board from the REPL."""

    if agent.work_board is None:
        console.print("[yellow]SuperAgent harness is disabled (--no-superagent).[/yellow]")
        return
    argument = command[len("/work") :].strip()
    parts = argument.split(maxsplit=2)
    action = parts[0].lower() if parts else "list"
    board = agent.work_board
    try:
        if action in {"", "list"}:
            items = board.snapshot()
            if not items:
                console.print("[dim]No work items yet. Ask the agent to plan a task.[/dim]")
                return
            table = Table(
                box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
            )
            table.add_column("ID", style="cyan", no_wrap=True)
            table.add_column("STAGE", no_wrap=True)
            table.add_column("TITLE", overflow="fold")
            table.add_column("LATEST", style="dim", overflow="fold")
            table.add_column("SCOPE", style="dim", no_wrap=True)
            for item in items:
                reports = item.get("reports") or []
                latest = str((reports[-1].get("summary") if reports else "") or "")
                attention = item.get("attention")
                if isinstance(attention, dict) and attention.get("status") == "pending":
                    latest = f"Q: {attention.get('question')}"
                stage = str(item.get("stage") or "queued")
                table.add_row(
                    f"W{item['id']}",
                    Text(STAGE_LABELS.get(stage, stage), style=_STAGE_STYLES.get(stage, "")),
                    Text(str(item.get("title") or "")),
                    Text(_preview_tool_output(latest, 100)),
                    Text(str(item.get("scope") or "")),
                )
            console.print(table)
            summary = board.summary()
            console.print(
                f"[dim]{summary['open']} open, {summary['needs_person']} need a person "
                f"· /work show <id> · /work answer <id> <text> · /work stop <id>[/dim]"
            )
            return
        if action == "show":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work show <id>", style="yellow"))
                return
            _print_work_item(board, int(parts[1]))
            return
        if action == "new":
            title = argument[len("new") :].strip()
            if not title:
                console.print(Text("Usage: /work new <title>", style="yellow"))
                return
            item = board.create(
                title,
                scope=agent.harness_policy.scope,
                strength="explicit",
                policy_version=agent.harness_policy.version,
            )
            agent._activate_work_item(item)
            console.print(
                f"[green]Created W{item['id']}:[/green] {item['title']} "
                f"[dim](active scope {item['scope']})[/dim]"
            )
            return
        if action == "answer":
            if len(parts) < 3 or not parts[1].isdigit():
                console.print(Text("Usage: /work answer <id> <text>", style="yellow"))
                return
            item = board.answer(int(parts[1]), parts[2])
            console.print(f"[green]Recorded the answer for W{item['id']}.[/green]")
            _print_work_item(board, int(parts[1]))
            return
        if action == "stop":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work stop <id> [reason]", style="yellow"))
                return
            reason = parts[2] if len(parts) > 2 else ""
            item = board.stop(int(parts[1]), reason)
            console.print(f"[yellow]Stopped W{item['id']}.[/yellow]")
            return
        if action == "complete":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work complete <id>", style="yellow"))
                return
            item = board.complete(int(parts[1]), "completed from the CLI")
            console.print(f"[green]Completed W{item['id']}.[/green]")
            return
        if action == "accept":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work accept <id>", style="yellow"))
                return
            item = board.accept(int(parts[1]), agent.harness_policy)
            agent._activate_work_item(item)
            console.print(
                f"[green]Accepted W{item['id']}; it is now open and active "
                f"(scope {item['scope']}).[/green]"
            )
            return
        if action == "activate":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work activate <id>", style="yellow"))
                return
            item = board.get(int(parts[1]))
            if item is None:
                console.print(f"[red]Unknown work item W{parts[1]}.[/red]")
                return
            agent._activate_work_item(item)
            console.print(
                f"[green]Active mandate: W{item['id']} scope={item.get('scope')}.[/green]"
            )
            return
        if action == "dispatch":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work dispatch <id>", style="yellow"))
                return
            console.print(f"[dim]Dispatching W{parts[1]}; this runs a worker turn...[/dim]")
            result = agent._dispatch_work_item(int(parts[1]))
            console.print(Panel(result, title=f"Dispatch W{parts[1]}", border_style="cyan"))
            return
        if action == "assignments":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work assignments <id>", style="yellow"))
                return
            item = board.get(int(parts[1]))
            if item is None:
                console.print(f"[red]Unknown work item W{parts[1]}.[/red]")
                return
            assignments = item.get("assignments") or []
            if not assignments:
                console.print("[dim]No assignments yet.[/dim]")
                return
            table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)
            table.add_column("ID", style="cyan")
            table.add_column("EXECUTOR")
            table.add_column("STATUS")
            table.add_column("WORKSPACE", overflow="fold")
            for assignment in assignments:
                table.add_row(
                    str(assignment.get("id")),
                    str(assignment.get("executor")),
                    str(assignment.get("status")),
                    str(assignment.get("workspace") or ""),
                )
            console.print(table)
            return
        if action == "cleanup":
            if len(parts) < 2 or not parts[1].isdigit():
                console.print(Text("Usage: /work cleanup <id>", style="yellow"))
                return
            if agent.worktree_manager is None:
                console.print("[yellow]Worktree isolation is unavailable.[/yellow]")
                return
            result = agent.worktree_manager.remove(int(parts[1]))
            if result.get("removed"):
                board.set_workspace(
                    int(parts[1]), "", branch="", error="worktree removed"
                )
            console.print(
                "[green]Removed worktree.[/green]"
                if result.get("removed")
                else f"[yellow]Nothing removed: {result.get('error') or 'not found'}[/yellow]"
            )
            return
        if action == "revalidate":
            revoked = board.revalidate(agent.harness_policy)
            if not revoked:
                console.print("[green]All open mandates still hold.[/green]")
            for item in revoked:
                console.print(
                    f"[yellow]Revoked W{item['id']}: {item.get('revoked_reason')}[/yellow]"
                )
            return
        if action == "rules":
            rules = agent.harness_policy.rules
            if not rules:
                console.print(
                    "[dim]No autonomy rules configured. Inferred work is refused "
                    "unless a rule matches; add `autonomy_rules` to config.toml.[/dim]"
                )
                return
            table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)
            table.add_column("ID", style="cyan")
            table.add_column("SCOPE")
            table.add_column("ON")
            table.add_column("INSTRUCTION", overflow="fold")
            for rule in rules:
                table.add_row(
                    rule.id,
                    rule.scope,
                    "yes" if rule.enabled else "no",
                    rule.instruction,
                )
            console.print(table)
            return
        if action in {"decisions", "triggers"}:
            ledger = agent.harness_ledger
            if ledger is None:
                console.print("[yellow]Harness ledger is disabled.[/yellow]")
                return
            limit = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 12
            rows = ledger.recent(action[:-1], limit=limit)
            if not rows:
                console.print("[dim]No records yet.[/dim]")
                return
            table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)
            table.add_column("AT", style="dim", no_wrap=True)
            table.add_column("KIND")
            table.add_column("DETAIL", overflow="fold")
            for row in rows:
                detail = str(
                    row.get("reason")
                    or row.get("summary")
                    or row.get("source")
                    or row.get("action")
                    or ""
                )
                table.add_row(str(row.get("at")), str(row.get("kind")), detail)
            console.print(table)
            return
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return
    console.print(
        Text(
            "Usage: /work [list | show <id> | new <title> | accept <id> | "
            "activate <id> | dispatch <id> | assignments <id> | cleanup <id> | "
            "answer <id> <text> | stop <id> | complete <id> | rules | "
            "decisions [N] | triggers [N] | revalidate]",
            style="yellow",
        )
    )


def _print_work_item(board, item_id: int) -> None:
    item = board.get(item_id)
    if item is None:
        console.print(f"[red]Unknown work item W{item_id}.[/red]")
        return
    stage = item_stage(item)
    lines = [
        f"[bold]W{item['id']}[/bold]  {item.get('title', '')}",
        f"[dim]stage[/dim]     {STAGE_LABELS.get(stage, stage)}",
        f"[dim]mandate[/dim]   scope={item.get('scope')} · "
        f"strength={item.get('strength')} · policy={item.get('policy_version') or 'n/a'}"
        + (f" · rules={', '.join(item.get('rules') or [])}" if item.get("rules") else ""),
    ]
    if item.get("objective"):
        lines.append(f"[dim]objective[/dim] {item['objective']}")
    if item.get("workspace"):
        lines.append(f"[dim]workspace[/dim] {item['workspace']}")
    if item.get("prepare_error"):
        lines.append(f"[yellow]isolation[/yellow] {item['prepare_error']}")
    assignments = item.get("assignments") or []
    if assignments:
        latest = assignments[-1]
        lines.append(
            f"[dim]assignment[/dim] {latest.get('id')} [{latest.get('status')}] "
            f"{latest.get('executor')} {latest.get('workspace', '')}"
        )
    if item.get("mandate_status") == "revoked":
        lines.append(f"[red]mandate revoked[/red] {item.get('revoked_reason', '')}")
    reports = item.get("reports") or []
    if reports:
        lines.append("")
        for report in reports:
            lines.append(
                f"[cyan]{report.get('kind')}[/cyan] {report.get('summary')}"
                + (f"\n  [dim]tests:[/dim] {report['tests']}" if report.get("tests") else "")
                + (f"\n  [dim]risks:[/dim] {report['risks']}" if report.get("risks") else "")
            )
    attention = item.get("attention")
    if isinstance(attention, dict):
        lines.append("")
        lines.append(f"[yellow]question[/yellow] {attention.get('question')}")
        if attention.get("options"):
            lines.append(f"[dim]options[/dim] {' / '.join(attention['options'])}")
        if attention.get("answer"):
            lines.append(f"[green]answer[/green] {attention['answer']}")
    console.print(Panel("\n".join(lines), title=f"Work item W{item['id']}", border_style="cyan"))


def _command_jobs(command: str, agent: Agent) -> None:
    if agent.job_manager is None:
        console.print("[yellow]Background jobs are disabled (--no-background-jobs).[/yellow]")
        return
    argument = command[len("/jobs") :].strip()
    parts = argument.split(maxsplit=2)
    action = parts[0].lower() if parts else "list"
    manager = agent.job_manager
    if action in {"", "list"}:
        jobs = manager.list(limit=20)
        if not jobs:
            console.print("[dim]No background jobs.[/dim]")
            return
        table = Table(
            box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
        )
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("STATUS", no_wrap=True)
        table.add_column("COMMAND", overflow="fold")
        table.add_column("EXIT", justify="right", no_wrap=True)
        table.add_column("ELAPSED", justify="right", no_wrap=True)
        styles = {
            "running": "cyan",
            "completed": "green",
            "failed": "bold red",
            "killed": "yellow",
            "interrupted": "yellow",
        }
        for job in jobs:
            table.add_row(
                job["id"],
                Text(job["status"], style=styles.get(job["status"], "")),
                Text(job["command"]),
                Text(str(job["exit_code"]) if job.get("exit_code") is not None else "-"),
                Text(f"{job.get('elapsed_s', 0):.1f}s"),
            )
        console.print(table)
        console.print(
            "[dim]/jobs output <id> · /jobs wait <id> · /jobs kill <id>[/dim]"
        )
        return
    if len(parts) < 2:
        console.print(Text("Usage: /jobs [list | output <id> | wait <id> | kill <id>]",
                           style="yellow"))
        return
    job_id = parts[1]
    job = manager.get(job_id)
    if job is None:
        console.print(f"[red]Unknown job {job_id}.[/red]")
        return
    if action == "output":
        console.print(Panel(manager.output(job_id, tail=8_000), title=f"{job_id} output"))
    elif action == "wait":
        job = manager.wait(job_id, timeout=5)
        console.print(
            f"{job_id}: [cyan]{job.status}[/cyan]"
            + (f" (exit {job.exit_code})" if job.exit_code is not None else "")
        )
    elif action == "kill":
        job = manager.kill(job_id)
        console.print(f"{job_id}: [yellow]{job.status}[/yellow]")
    else:
        console.print(Text("Usage: /jobs [list | output <id> | wait <id> | kill <id>]",
                           style="yellow"))


def _command_health(agent: Agent) -> None:
    if not agent.superagent:
        console.print("[yellow]SuperAgent harness is disabled (--no-superagent).[/yellow]")
        return
    from .harness.health import load_health_snapshot

    snapshot = load_health_snapshot(
        agent.workspace.root,
        autonomy_mode=agent.harness_policy.mode,
        enabled_rules=len(agent.harness_policy.enabled_rules()),
    )
    styles = {"ok": "green", "attention": "yellow", "error": "bold red"}
    table = Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False)
    table.add_column("CHECK", style="cyan")
    table.add_column("STATUS")
    table.add_column("DETAIL", overflow="fold")
    for check in snapshot["checks"]:
        table.add_row(
            check["name"],
            Text(check["status"], style=styles.get(check["status"], "")),
            Text(check["detail"]),
        )
    console.print(table)
    console.print(
        f"[dim]overall:[/dim] {snapshot['status']} · "
        f"ledger {snapshot['ledger'].get('total', 0)} records"
    )


def _command_autonomy(command: str, agent: Agent, config: Config) -> None:
    argument = command[len("/autonomy") :].strip().lower()
    if agent.work_board is None:
        console.print("[yellow]SuperAgent harness is disabled (--no-superagent).[/yellow]")
        return
    if argument in {"off", "observe", "auto"}:
        agent.harness_policy.mode = argument
        config.autonomy_mode = argument
        revoked = agent.work_board.revalidate(agent.harness_policy)
        if agent.harness_ledger is not None:
            agent.harness_ledger.record(
                "policy",
                mode=argument,
                scope=agent.harness_policy.scope,
                version=agent.harness_policy.version,
                rules=[rule.id for rule in agent.harness_policy.enabled_rules()],
                revoked=[item["id"] for item in revoked],
            )
        console.print(
            f"[green]Autonomy mode:[/] [cyan]{argument}[/cyan] "
            f"(policy {agent.harness_policy.version})"
        )
        for item in revoked:
            console.print(
                f"[yellow]Revoked inferred W{item['id']}: "
                f"{item.get('revoked_reason')}[/yellow]"
            )
        return
    policy = agent.harness_policy
    console.print(
        f"Autonomy: [cyan]{policy.mode}[/cyan] · scope [cyan]{policy.scope}[/cyan] · "
        f"policy [dim]{policy.version}[/dim] · "
        f"{len(policy.enabled_rules())}/{len(policy.rules)} rule(s) enabled"
    )
    console.print("[dim]Usage: /autonomy [off|observe|auto][/dim]")


def _split_search_arguments(argument: str) -> tuple[str, str | None]:
    """Separate ``/search`` text from an optional ``--as-of`` value."""

    tokens = argument.split()
    query: list[str] = []
    as_of: str | None = None
    position = 0
    while position < len(tokens):
        token = tokens[position]
        if token in {"--as-of", "--at", "--asof"} and position + 1 < len(tokens):
            as_of = tokens[position + 1]
            position += 2
            continue
        if token.startswith(("--as-of=", "--at=", "--asof=")):
            as_of = token.split("=", 1)[1]
            position += 1
            continue
        query.append(token)
        position += 1
    return " ".join(query).strip(), as_of


def _command_tree(agent: Agent) -> None:
    """Show every turn and branch in the current session."""

    tree = agent.session_tree
    if tree.empty:
        console.print("[dim]No completed turns yet.[/dim]")
        return
    table = Table(
        box=None, padding=(0, 1), pad_edge=False, show_header=True, show_edge=False
    )
    table.add_column("TURN", no_wrap=True)
    table.add_column("ID", no_wrap=True)
    table.add_column("MSGS", justify="right", no_wrap=True)
    table.add_column("WHEN", style="dim", no_wrap=True)
    table.add_column("PREVIEW", overflow="fold", ratio=1)
    for row in tree.display_rows():
        current = bool(row["current"])
        table.add_row(
            Text(f"{row['prefix']}[{row['index']}]"),
            Text(row["id"] + (" *" if current else ""), style="bold cyan" if current else "cyan"),
            str(row["messages"]),
            short_time(row["created_at"]),
            Text(row["preview"] or "(empty turn)"),
        )
    console.print(table)
    console.print(
        "[dim]* = current position   /rewind <#> or /rewind <id> selects a turn; "
        "the next message starts a new branch[/dim]"
    )


def _command_rewind(command: str, agent: Agent, config: Config) -> None:
    """Move the live conversation to an earlier turn without deleting branches."""

    tree = agent.session_tree
    if tree.empty:
        console.print("[dim]No completed turns to rewind to yet.[/dim]")
        return
    argument = command[len("/rewind") :].strip()
    rows = tree.display_rows()
    target: str | None = None
    if not argument:
        chosen = pick_tree_node(
            rows, console=console, title="Rewind to an earlier turn"
        )
        if chosen is None:
            console.print("[dim]Rewind cancelled.[/dim]")
            return
        target = str(chosen["id"])
    else:
        node = tree.find(argument)
        if node is None:
            console.print(
                f"[yellow]Unknown turn '{argument}'.[/yellow] Run /tree to list turns."
            )
            return
        target = node.id
    if target == tree.current:
        console.print(f"[dim]Already at turn {target}.[/dim]")
        return
    previous = tree.current or "start"
    try:
        messages = agent.rewind(target)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        return
    _save_agent_session(agent, config, force=True)
    row = next((item for item in rows if item["id"] == target), None)
    label = f" (turn {row['index']})" if row else ""
    console.print(
        f"[bold green]Rewound[/bold green] {previous} -> [cyan]{target}[/cyan]{label} "
        f"({len(messages)} messages restored)."
    )
    console.print(
        "[dim]The old continuation is kept. Ask a new question to branch from "
        "here; /tree shows both paths.[/dim]"
    )
    _print_transcript(agent)


def _command_resume(command: str, agent: Agent, config: Config) -> None:
    """``/resume`` opens the picker; ``/resume <#>`` and ``/resume <id>`` also work."""

    argument = command[len("/resume") :].strip()
    show_all = argument in {"--all", "all"}
    if show_all:
        argument = ""
    sessions = _workspace_sessions(agent, show_all=show_all)
    if not argument:
        if not sessions:
            console.print("[dim]No saved sessions found.[/dim]")
            return
        chosen = pick_session(
            sessions,
            console=console,
            current_id=agent.session_id,
            show_workspace=show_all,
        )
        if chosen is None:
            console.print("[dim]Resume cancelled.[/dim]")
            return
        _restore_session(agent, config, str(chosen["id"]))
        return
    if argument.isdigit():
        index = int(argument)
        if not 1 <= index <= len(sessions):
            console.print(
                f"[yellow]No session #{index}.[/yellow] Run /sessions to list them."
            )
            return
        _restore_session(agent, config, str(sessions[index - 1]["id"]))
        return
    if argument == "latest":
        recent = latest_session(agent.workspace.root) or latest_session(None)
        if not recent:
            console.print("[dim]No saved sessions found.[/dim]")
            return
        _restore_session(agent, config, str(recent["id"]))
        return
    _restore_session(agent, config, argument)


def _session_table(
    sessions: list[dict], current_id: str | None, *, show_workspace: bool = False
) -> Table:
    table = Table(
        box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
    )
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("WHEN", style="cyan", no_wrap=True)
    table.add_column("TURNS", justify="right", no_wrap=True)
    table.add_column("MODEL", no_wrap=True)
    if show_workspace:
        table.add_column("WORKSPACE", no_wrap=True)
    table.add_column("PREVIEW", style="dim", overflow="ellipsis", ratio=1)
    for index, session in enumerate(sessions, start=1):
        marker = f"{index} *" if session.get("id") == current_id else str(index)
        cells: list = [
            marker,
            short_time(session.get("saved_at")),
            str(session.get("turns", "?")),
            str(session.get("model") or "?"),
        ]
        if show_workspace:
            cells.append(workspace_name(session.get("workspace")) or "-")
        cells.append(Text(truncate_text(session.get("preview"), 72)))
        table.add_row(*cells)
    return table


def _command_sessions(command: str, agent: Agent) -> None:
    show_all = command.endswith("--all")
    sessions = _workspace_sessions(agent, show_all=show_all)
    if not sessions:
        console.print("[dim]No saved sessions for this workspace.[/dim]")
        return
    console.print(_session_table(sessions, agent.session_id, show_workspace=show_all))
    console.print(
        "[dim]* = current session   /resume opens the picker; "
        "/resume <#> or /resume <id> restores directly[/dim]"
    )


def _format_status_value(value) -> Text:
    if value is None:
        return Text("-", style="dim")
    if isinstance(value, dict):
        text = json.dumps(value, ensure_ascii=False, default=str)
    elif isinstance(value, list):
        text = ", ".join(str(item) for item in value) if value else "-"
    else:
        text = str(value)
    if len(text) > 240:
        text = text[:237] + "..."
    return Text(text, style="dim")


def _status_table(agent: Agent) -> Table:
    table = Table(
        box=None, padding=(0, 1), pad_edge=False, show_header=False, show_edge=False
    )
    table.add_column("FIELD", style="cyan", no_wrap=True)
    table.add_column("VALUE", overflow="fold", ratio=1)
    for key, value in agent.status().items():
        table.add_row(key.replace("_", " "), _format_status_value(value))
    return table


def _memory_table(records) -> Table:
    table = Table(
        box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
    )
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("LAYER", no_wrap=True)
    table.add_column("KIND", no_wrap=True)
    table.add_column("CONF", justify="right", no_wrap=True)
    table.add_column("CONTENT", overflow="fold", ratio=1)
    for record in records:
        table.add_row(
            Text(str(record.id)),
            str(record.effective_layer()),
            str(record.kind),
            f"{record.confidence:.2f}",
            Text(record.content),
        )
    return table


def _handle_memory(command: str, agent: Agent) -> None:
    store = agent.memory_store
    if store is None:
        console.print("[yellow]Long-term memory is disabled (--no-memory).[/yellow]")
        return
    _, _, tail = command.partition(" ")
    action, _, argument = tail.partition(" ")
    action = action or "list"
    argument = argument.strip()
    if action == "search":
        if not argument:
            console.print(
                Text("Usage: /memory search <query> [--as-of <date>]", style="yellow")
            )
            return
        as_of = None
        query = argument
        if " --as-of " in argument:
            query, _, as_of = argument.partition(" --as-of ")
            query, as_of = query.strip(), as_of.strip()
        elif argument.startswith("--as-of "):
            query, as_of = "", argument[len("--as-of "):].strip()
        if not query:
            console.print(
                Text("Usage: /memory search <query> [--as-of <date>]", style="yellow")
            )
            return
        try:
            hits = store.search(query, k=10, as_of=as_of or None)
        except ValueError as exc:
            console.print(Text(f"Invalid --as-of value: {exc}", style="yellow"))
            return
        if not hits:
            console.print("[dim]No relevant memories.[/dim]")
            return
        console.print(_memory_table([hit.record for hit in hits]))
    elif action == "forget":
        if not argument:
            console.print(Text("Usage: /memory forget <id>", style="yellow"))
        else:
            console.print(
                "[green]Forgotten.[/green]"
                if store.forget(argument) else "[yellow]Memory not found.[/yellow]"
            )
    elif action == "gc":
        console.print(f"[green]Garbage-collected {store.gc()} memories.[/green]")
    elif action == "consolidate":
        result = store.consolidate()
        console.print(
            "[green]Consolidated:[/] "
            f"promoted={result['promoted']}, merged={result['merged']}, "
            f"archived={result['archived']}."
        )
    elif action == "layers":
        console.print_json(
            json.dumps(store.stats()["layers"], ensure_ascii=False, default=str)
        )
    elif action == "stats":
        console.print_json(json.dumps(store.stats(), ensure_ascii=False, default=str))
    elif action == "list":
        records = store.list(limit=50, layer=argument or None)
        if not records:
            console.print("[dim]Memory is empty.[/dim]")
            return
        console.print(_memory_table(records))
    else:
        console.print(Text(
            "Usage: /memory [list [layer]|search <q>|layers|consolidate|stats|"
            "forget <id>|gc]",
            style="yellow",
        ))


def _handle_evolution(command: str, agent: Agent) -> None:
    engine = agent.evolution_engine
    if engine is None:
        console.print(
            "[yellow]Self-evolution is disabled. Start with --evolve or set "
            "evolution = true in the config.[/yellow]"
        )
        return
    _, _, tail = command.partition(" ")
    action, _, argument = tail.partition(" ")
    action = action or "status"
    argument = argument.strip()
    if action == "status":
        console.print_json(json.dumps(engine.status(), ensure_ascii=False, default=str))
        lessons = engine.store.active_lessons()
        if lessons:
            table = Table(
                box=box.SIMPLE_HEAD, padding=(0, 1), pad_edge=False, show_edge=False
            )
            table.add_column("ID", style="cyan", no_wrap=True)
            table.add_column("CATEGORY", no_wrap=True)
            table.add_column("H/X", justify="right", no_wrap=True)
            table.add_column("CONTENT", overflow="fold", ratio=1)
            for lesson in lessons:
                table.add_row(
                    Text(lesson.id),
                    lesson.category,
                    f"{lesson.helpful}/{lesson.harmful}",
                    Text(lesson.content),
                )
            console.print(table)
        proposals = engine.store.proposal_lessons()
        if proposals:
            console.print(
                f"[dim]{len(proposals)} proposal(s): "
                "/evolve promote <id> | /evolve reject <id>[/dim]"
            )
    elif action == "run":
        outcome = engine.reflect_recent()
        console.print(
            "[green]Reflection:[/] "
            f"episodes={int(outcome.episode_recorded)}, "
            f"candidates={outcome.candidates}, proposals={outcome.proposals}, "
            f"promotions={outcome.promotions}."
        )
    elif action == "promote":
        if not argument:
            console.print(Text("Usage: /evolve promote <id>", style="yellow"))
            return
        lesson = engine.promote(argument)
        if lesson is None:
            console.print("[yellow]Unknown or already active lesson.[/yellow]")
            return
        console.print(
            f"[green]Promoted {lesson.id} at playbook version "
            f"{engine.store.stats()['version']}.[/green]"
        )
    elif action == "reject":
        if not argument:
            console.print(Text("Usage: /evolve reject <id>", style="yellow"))
            return
        console.print(
            "[green]Rejected.[/green]"
            if engine.reject(argument) else "[yellow]Unknown proposal.[/yellow]"
        )
    elif action == "rollback":
        try:
            target = engine.rollback(argument or None)
        except ValueError as exc:
            console.print(Text(f"Rollback failed: {exc}", style="yellow"))
        else:
            console.print(f"[green]Rolled back to playbook v{target}.[/green]")
    elif action == "mode":
        if not argument:
            console.print(Text("Usage: /evolve mode off|observe|auto", style="yellow"))
            return
        try:
            engine.set_mode(argument)
        except ValueError as exc:
            console.print(Text(str(exc), style="yellow"))
        else:
            console.print(f"[green]Self-evolution mode: {engine.mode}[/green]")
    else:
        console.print(Text(
            "Usage: /evolve [status|run|promote <id>|reject <id>|"
            "rollback [version]|mode off|observe|auto]",
            style="yellow",
        ))


def _make_ask():
    """Bind the ask_user tool to this terminal. None keeps it non-blocking."""

    if not sys.stdin.isatty():
        return None

    def ask(question: str, options: list[str]) -> str:
        renderer = _ACTIVE_RENDERER[-1] if _ACTIVE_RENDERER else None
        if renderer is not None:
            renderer.pause_for_input()
        try:
            console.print(Panel(question, title="Agent question", border_style="cyan"))
            for index, option in enumerate(options, 1):
                console.print(f"  [cyan]{index}[/cyan]. {option}")
            suffix = " or a number" if options else ""
            return pt_prompt(f"Your answer{suffix} > ").strip()
        except (EOFError, KeyboardInterrupt):
            return ""
        finally:
            if renderer is not None:
                renderer.resume_after_input()

    return ask


def _make_approval():
    """Interactive approval for policy-blocked tools."""

    always: set[str] = set()

    def approve(name: str, arguments: dict, reason: str) -> bool:
        if name in always:
            return True
        if not sys.stdin.isatty():
            console.print(f"[yellow]Blocked:[/] {reason} (non-interactive)")
            return False
        from .executor import redact_data

        console.print(f"\n[yellow]Approval required:[/] {reason}")
        console.print(f"[dim]{name}({_brief(redact_data(arguments))})[/dim]")
        try:
            answer = pt_prompt("Allow? [y]es/[n]o/[a]lways: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        if answer in {"a", "always"}:
            always.add(name)
            return True
        return answer in {"y", "yes"}

    return approve


_HELP_ROWS = (
    ("/status", "Runtime, task, session, and last-run metrics"),
    ("/session", "Current session id and turn count"),
    ("/new", "Save this chat and start a fresh session"),
    ("/tools", "Available tools and risk classes"),
    ("/skills", "Discovered skill catalog"),
    ("/tasks", "Current task board"),
    ("/work ...", "Work items: list | show | new | accept | activate | dispatch | rules | decisions"),
    ("/autonomy [mode]", "Show or change inferred-work policy (off | observe | auto)"),
    ("/jobs ...", "Background jobs: list | output | wait | kill"),
    ("/health", "Harness health: board, jobs, outbox, rules and worktrees"),
    ("/model [name]", "Show or change the model"),
    ("/effort [level]", "Thinking effort: auto | off | low | medium | high | max"),
    ("/reasoning [brief|full|off]", "How much reasoning text is shown"),
    ("/rounds [N]", "Show or change the per-turn round limit"),
    ("/dashboard [port]", "Open the local cockpit with trace waterfall"),
    ("/tokens", "Last-turn token usage and estimated cost"),
    ("/cost", "This turn plus the persistent usage ledger"),
    ("/compact [N]", "Summarise history now, keeping the last N messages"),
    (
        "/compact-mode [static|dynamic]",
        "Choose fixed-threshold or adaptive rolling context compaction "
        "(default: static)",
    ),
    ("/diff", "Files changed this session"),
    ("/undo", "Restore files changed this session"),
    ("/index", "Build or update the code index (--force rebuilds)"),
    ("/search <q> [--as-of date]", "Hybrid search; as-of includes archived revisions"),
    ("/memory ...", "list | search | layers | consolidate | stats | forget | gc"),
    ("/evolve ...", "status | run | promote <id> | reject <id> | rollback [ver] | mode"),
    ("/save [name]", "Atomically save the session (optional custom ID)"),
    ("/sessions", "List saved sessions (--all for every workspace)"),
    ("/resume [id]", "Pick a saved conversation, or restore <#> / <id>"),
    ("/tree", "Show every turn and branch in this session"),
    ("/rewind [turn]", "Go back to an earlier turn; old turns stay as a branch"),
    ("/transcript [N]", "Replay the full conversation (optionally the last N turns)"),
    ("/trace", "Trace file location"),
    ("/config", "Effective redacted configuration"),
    ("/reset", "Reset conversation state"),
    ("quit", "Exit"),
)


def _show_help() -> None:
    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan", no_wrap=True)
    table.add_column(style="dim", overflow="fold")
    for command, description in _HELP_ROWS:
        table.add_row(Text(command), Text(description))
    console.print(
        Panel(table, title="CastorCoder Help", border_style="dim", padding=(0, 1))
    )
    console.print(
        "[dim]Enter submits; Esc+Enter inserts a newline. Sessions save "
        "automatically; bare /resume opens the conversation picker.[/dim]"
    )


def _brief(arguments: dict, max_length: int = 100) -> str:
    text = ", ".join(f"{key}={repr(value)[:50]}" for key, value in arguments.items())
    return text[:max_length] + ("..." if len(text) > max_length else "")


if __name__ == "__main__":
    sys.exit(main())
