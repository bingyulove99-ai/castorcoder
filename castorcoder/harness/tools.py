"""Model-facing tools for work items, dispatch and background jobs."""

from __future__ import annotations

from typing import Any

from ..tools.base import Tool
from .board import WorkBoard
from .jobs import BackgroundJobManager
from .models import STAGE_LABELS, item_stage, item_summary
from .policy import HarnessPolicy


def _clip(text: object, limit: int = 500) -> str:
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


class WorkItemTool(Tool):
    name = "work_item"
    description = (
        "Track one bounded unit of authorized work (a ticket) with a mandate, "
        "reports and at most one pending question. Use create for substantial "
        "multi-step work, report progress/waiting/ready/blocked/failed/dropped, "
        "and ask when a person must decide. Stages are derived from reports: "
        "ready = awaiting review, blocked/failed = needs a person, waiting = idle. "
        "Inferred work must match an enabled autonomy rule (name one or use its "
        "keywords). Use dispatch to run an isolated worker for the item."
    )
    # A board update is internal bookkeeping, not a workspace mutation, so it
    # must remain available in plan mode as well.
    risk = "read"
    parallel_safe = False
    cacheable = False
    # Dispatch runs a nested worker synchronously; ordinary board actions are
    # fast, so the generous bound only applies to the delegated turn.
    timeout_s = 900.0
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "create", "list", "show", "report", "ask", "answer",
                    "complete", "stop", "activate", "deactivate", "dispatch",
                ],
            },
            "work_id": {"type": "integer", "description": "Work item id (W1 -> 1)"},
            "title": {"type": "string", "description": "Short work item title"},
            "objective": {"type": "string", "description": "What result the user asked for"},
            "scope": {
                "type": "string",
                "enum": ["read", "edit", "execute", "full"],
                "description": "Mandate scope; defaults to the policy scope",
            },
            "strength": {
                "type": "string",
                "enum": ["explicit", "inferred"],
                "description": "explicit for a user request, inferred for proactive work",
            },
            "rules": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Enabled autonomy rule ids supporting inferred work",
            },
            "kind": {
                "type": "string",
                "enum": [
                    "progress", "waiting", "ready", "blocked",
                    "failed", "dropped", "completed",
                ],
            },
            "summary": {"type": "string", "description": "One-line report"},
            "details": {"type": "string", "description": "Evidence and what changed"},
            "tests": {"type": "string", "description": "Checks actually run"},
            "risks": {"type": "string", "description": "Known risks or remaining work"},
            "question": {"type": "string", "description": "One concrete question"},
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Short suggested answers",
            },
            "answer": {"type": "string", "description": "Answer for action=answer"},
            "outcome": {"type": "string", "description": "Final outcome for complete"},
            "reason": {"type": "string", "description": "Reason for stop"},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        board: WorkBoard,
        policy: HarnessPolicy,
        ask_callback=None,
        *,
        ledger=None,
        activate_callback=None,
        dispatcher=None,
    ) -> None:
        self.board = board
        self.policy = policy
        self.ask_callback = ask_callback
        self.ledger = ledger
        self.activate_callback = activate_callback
        self.dispatcher = dispatcher

    def execute(
        self,
        action: str,
        work_id: int | None = None,
        title: str | None = None,
        objective: str | None = None,
        scope: str | None = None,
        strength: str = "explicit",
        rules: list[str] | None = None,
        kind: str | None = None,
        summary: str | None = None,
        details: str | None = None,
        tests: str | None = None,
        risks: str | None = None,
        question: str | None = None,
        options: list[str] | None = None,
        answer: str | None = None,
        outcome: str | None = None,
        reason: str | None = None,
    ) -> str:
        try:
            if action == "list":
                return self.board.render()
            if action == "create":
                return self._create(
                    title or "", objective or "", scope, strength, rules or []
                )
            if action == "show":
                item = self._resolve(work_id)
                return self._render_item(item)
            if action == "report":
                if kind is None or summary is None:
                    return "Error: action=report requires kind and summary"
                item = self.board.report(
                    self._resolve(work_id)["id"],
                    kind,
                    summary,
                    details=details or "",
                    tests=tests or "",
                    risks=risks or "",
                )
                return (
                    f"Work item W{item['id']} updated: "
                    f"{STAGE_LABELS.get(item_stage(item), item_stage(item))}\n"
                    + self._render_item(item)
                )
            if action == "ask":
                if not question:
                    return "Error: action=ask requires question"
                return self._ask(self._resolve(work_id)["id"], question, options or [])
            if action == "answer":
                if not answer:
                    return "Error: action=answer requires answer"
                item = self.board.answer(self._resolve(work_id)["id"], answer)
                return f"Recorded the answer for W{item['id']}.\n" + self._render_item(item)
            if action == "complete":
                item = self.board.complete(
                    self._resolve(work_id)["id"], outcome or "completed"
                )
                self._deactivate(item)
                return f"Work item W{item['id']} completed.\n" + self._render_item(item)
            if action == "stop":
                item = self.board.stop(self._resolve(work_id)["id"], reason or "")
                self._deactivate(item)
                return f"Work item W{item['id']} stopped.\n" + self._render_item(item)
            if action == "activate":
                item = self._resolve(work_id)
                self._activate(item)
                return (
                    f"Activated W{item['id']} with scope={item.get('scope')}.\n"
                    + self._render_item(item)
                )
            if action == "deactivate":
                self._deactivate(None)
                return "No active work item; tool scope is unrestricted."
            if action == "dispatch":
                item = self._resolve(work_id)
                if self.dispatcher is None:
                    return "Error: no worker dispatcher is configured"
                if item.get("status") != "open":
                    return f"Error: W{item['id']} is not open"
                return str(self.dispatcher(item["id"]))
        except ValueError as exc:
            return f"Error: {exc}"
        return f"Error: unknown action '{action}'"

    # ---- helpers -----------------------------------------------------
    def _create(
        self,
        title: str,
        objective: str,
        scope: str | None,
        strength: str,
        rule_ids: list[str],
    ) -> str:
        work_scope = scope or self.policy.scope
        text = f"{title} {objective}".strip()
        detail = self.policy.evaluate(
            strength,
            rule_ids=rule_ids,
            text=text,
            work_scope=work_scope,
        )
        outcome = str(detail["outcome"])
        if outcome in {"refused", "ignored"}:
            self._decision(
                title=title,
                strength=strength,
                scope=work_scope,
                outcome=outcome,
                reason=str(detail["reason"]),
                rules=list(rule_ids),
            )
            label = "Refused" if outcome == "refused" else "Ignored"
            return (
                f"{label} by the autonomy policy: {detail['reason']}.\n"
                "Explicit user requests always work; inferred work needs an "
                "enabled rule in config (see `autonomy_rules`)."
            )
        item = self.board.create(
            title,
            objective,
            scope=work_scope,
            strength=strength,
            policy_version=self.policy.version,
            rules=list(detail["rules"]),
            proposed=outcome == "observed",
        )
        self._decision(
            title=title,
            strength=strength,
            scope=work_scope,
            outcome=outcome,
            reason=str(detail["reason"]),
            rules=list(detail["rules"]),
            work_id=item["id"],
        )
        if item["status"] == "open":
            self._activate(item)
        state = (
            "recorded as observed; do not start it until the user accepts"
            if outcome == "observed"
            else "open"
        )
        return (
            f"Work item W{item['id']} {state} "
            f"(scope={item['scope']}, policy={self.policy.version}).\n"
            + self._render_item(item)
        )

    def _decision(self, **fields: Any) -> None:
        if self.ledger is None:
            return
        self.ledger.record(
            "decision",
            source="work_item",
            policy_version=self.policy.version,
            mode=self.policy.mode,
            **fields,
        )

    def _activate(self, item: dict[str, Any]) -> None:
        if self.activate_callback is not None:
            self.activate_callback(item)

    def _deactivate(self, item: dict[str, Any] | None) -> None:
        if self.activate_callback is not None:
            self.activate_callback(None)

    def _ask(self, item_id: int, question: str, options: list[str]) -> str:
        self.board.ask(item_id, question, options)
        text = (
            f"Question recorded on W{item_id}: {question}\n"
            "Stage is now awaiting_answer. Do not guess; end the turn or report blocked."
        )
        if options:
            text += "\nOptions: " + " / ".join(options)
        if self.ask_callback is None:
            return (
                text
                + f"\nThe user can answer with: /work answer {item_id} <text>"
            )
        try:
            reply = str(self.ask_callback(question, list(options)) or "").strip()
        except Exception as exc:
            return text + f"\nCould not reach the user: {type(exc).__name__}: {exc}"
        if not reply:
            return text + f"\nThe user gave no answer. /work answer {item_id} <text> records one later."
        answered = self.board.answer(item_id, reply)
        return (
            f"User answered: {reply}\n"
            + self._render_item(answered)
        )

    def _resolve(self, work_id: int | None) -> dict[str, Any]:
        if work_id is not None:
            item = self.board.get(int(work_id))
            if item is None:
                raise ValueError(f"Unknown work item: W{work_id}")
            return item
        open_items = [
            item for item in self.board.open_items() if item.get("status") == "open"
        ]
        if not open_items:
            raise ValueError(
                "No open work item; create one first or pass work_id"
            )
        return open_items[0]

    @staticmethod
    def _render_item(item: dict[str, Any]) -> str:
        lines = [item_summary(item)]
        if item.get("objective"):
            lines.append(f"Objective: {_clip(item['objective'])}")
        lines.append(
            f"Mandate: scope={item.get('scope')}, strength={item.get('strength')}, "
            f"policy={item.get('policy_version') or 'n/a'}"
            + (f", rules={', '.join(item.get('rules') or [])}" if item.get("rules") else "")
        )
        if item.get("workspace"):
            lines.append(f"Workspace: {item['workspace']}")
        reports = item.get("reports") or []
        for report in reports[-3:]:
            lines.append(
                f"- {report.get('kind')}: {_clip(report.get('summary'))}"
                + (f" | tests: {_clip(report['tests'], 240)}" if report.get("tests") else "")
                + (f" | risks: {_clip(report['risks'], 240)}" if report.get("risks") else "")
            )
        attention = item.get("attention")
        if isinstance(attention, dict):
            lines.append(
                f"Attention ({attention.get('status')}): {attention.get('question')}"
            )
            if attention.get("answer"):
                lines.append(f"Answer: {attention['answer']}")
        assignments = item.get("assignments") or []
        if assignments:
            latest = assignments[-1]
            lines.append(
                f"Assignment {latest.get('id')} [{latest.get('status')}] "
                f"{latest.get('executor')} {latest.get('workspace', '')}".strip()
            )
        return "\n".join(lines)


class WorkerReportTool(Tool):
    """A report tool scoped to the work item a dispatched worker owns."""

    name = "worker_report"
    description = (
        "Report progress, readiness, a block or a question for the work item "
        "assigned to this worker. Use ready only after verification; use "
        "blocked/failed when a person must act."
    )
    risk = "read"
    parallel_safe = False
    cacheable = False
    timeout_s = 15.0
    parameters = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["report", "ask", "status"]},
            "kind": {
                "type": "string",
                "enum": [
                    "progress", "waiting", "ready", "blocked",
                    "failed", "dropped", "completed",
                ],
            },
            "summary": {"type": "string"},
            "details": {"type": "string"},
            "tests": {"type": "string"},
            "risks": {"type": "string"},
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(self, board: WorkBoard, item_id: int) -> None:
        self.board = board
        self.item_id = int(item_id)

    def execute(
        self,
        action: str,
        kind: str | None = None,
        summary: str | None = None,
        details: str = "",
        tests: str = "",
        risks: str = "",
        question: str | None = None,
        options: list[str] | None = None,
    ) -> str:
        try:
            if action == "status":
                item = self.board.get(self.item_id)
                if item is None:
                    return f"Error: unknown work item W{self.item_id}"
                return WorkItemTool._render_item(item)
            if action == "report":
                if not kind or not summary:
                    return "Error: action=report requires kind and summary"
                item = self.board.report(
                    self.item_id,
                    kind,
                    summary,
                    details=details,
                    tests=tests,
                    risks=risks,
                )
                return (
                    f"W{item['id']} reported {kind}: {summary}\n"
                    f"Stage: {STAGE_LABELS.get(item_stage(item), item_stage(item))}"
                )
            if action == "ask":
                if not question:
                    return "Error: action=ask requires question"
                item = self.board.ask(self.item_id, question, options or [])
                return (
                    f"Question recorded on W{item['id']}; stage is awaiting_answer. "
                    "End the turn without guessing."
                )
        except ValueError as exc:
            return f"Error: {exc}"
        return f"Error: unknown action '{action}'"


class BackgroundJobTool(Tool):
    name = "background_job"
    description = (
        "Run and control long shell commands as background jobs. Start a job, "
        "keep working or end the turn; its result arrives automatically at the "
        "start of a later turn. Do not poll a running job. Actions: start, list, "
        "status, output, wait (bounded), kill."
    )
    risk = "execute"
    parallel_safe = False
    timeout_s = 15.0
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "list", "status", "output", "wait", "kill"],
            },
            "command": {"type": "string", "description": "Shell command to start"},
            "name": {"type": "string", "description": "Optional short job name"},
            "job_id": {"type": "string", "description": "Job id, e.g. job-1"},
            "timeout": {
                "type": "integer",
                "description": "Upper bound for wait, in seconds (max 5)",
            },
            "tail": {
                "type": "integer",
                "description": "Characters of output to return (default 4000)",
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        manager: BackgroundJobManager,
        shell_tool,
        *,
        wait_limit: int = 5,
    ) -> None:
        self.manager = manager
        self.shell_tool = shell_tool
        self.wait_limit = max(1, int(wait_limit))

    def execute(
        self,
        action: str,
        command: str | None = None,
        name: str = "",
        job_id: str | None = None,
        timeout: int = 5,
        tail: int = 4_000,
    ) -> str:
        if action == "list":
            return self.manager.render()
        if action == "start":
            if not command:
                return "Error: action=start requires command"
            from ..tools.bash import _check_dangerous

            warning = _check_dangerous(command)
            if warning:
                return (
                    f"Blocked: {warning}\nCommand: {command}\n"
                    "Use a narrower, reviewable command."
                )
            argv, use_shell, encoding = self.shell_tool._shell_for(command)
            try:
                job = self.manager.start(
                    command,
                    argv=argv,
                    use_shell=use_shell,
                    encoding=encoding,
                    name=name,
                )
            except ValueError as exc:
                return f"Error: {exc}"
            return (
                f"Started background job {job.id} (pid {job.pid}): {command}\n"
                "Do not poll it; continue with other work or end the turn. "
                "Its result is injected at the start of a later turn."
            )
        if not job_id:
            return "Error: this action requires job_id"
        if action == "status":
            job = self.manager.get(job_id)
            return self._describe(job) if job else f"Error: unknown job {job_id}"
        if action == "output":
            return self.manager.output(job_id, tail=max(200, min(int(tail), 20_000)))
        if action == "wait":
            bounded = max(0, min(int(timeout), self.wait_limit))
            job = self.manager.wait(job_id, timeout=bounded)
            if job is None:
                return f"Error: unknown job {job_id}"
            if job.status == "running":
                return (
                    f"{job_id} is still running after {bounded}s. "
                    "Do not keep polling; end the turn or do other work."
                )
            return self._describe(job) + "\n" + self.manager.output(job_id, tail=1_500)
        if action == "kill":
            job = self.manager.kill(job_id)
            return self._describe(job) if job else f"Error: unknown job {job_id}"
        return f"Error: unknown action '{action}'"

    @staticmethod
    def _describe(job) -> str:
        line = (
            f"{job.id} [{job.status}] {job.command} "
            f"(pid {job.pid}, {job.elapsed_s:.1f}s"
        )
        if job.exit_code is not None:
            line += f", exit {job.exit_code}"
        line += ")"
        if job.note:
            line += f" - {job.note}"
        return line
