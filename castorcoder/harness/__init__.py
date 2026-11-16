"""Super-agent harness: work items, mandates, background jobs and recovery.

The design follows the DeepSeek ``dsh-superagent`` prototype, adapted to a
single-workspace coding agent:

* a work item is the unit of authorized work (its *mandate*), with a stage
  derived from its latest report and any pending question for a person;
* reports use the same vocabulary (progress / waiting / ready / blocked /
  failed / dropped) so the CLI and dashboard can show what needs attention;
* long commands run as background jobs and wake the agent with their result
  instead of blocking a turn;
* a resumed session receives a recovery note and stale work is marked
  interrupted before the model repeats an outside action.

The harness is observability and coordination, not a second sandbox: the
existing workspace/path/permission policy remains the security boundary.
"""

from .board import WorkBoard
from .jobs import BackgroundJobManager, Job
from .ledger import HarnessLedger
from .models import (
    REPORT_KINDS,
    STAGE_LABELS,
    item_stage,
    item_summary,
    needs_person,
)
from .outbox import NotificationOutbox
from .policy import HarnessPolicy
from .rules import AutonomyRule, parse_rules
from .worktree import WorktreeManager

__all__ = [
    "AutonomyRule",
    "BackgroundJobManager",
    "HarnessLedger",
    "HarnessPolicy",
    "Job",
    "NotificationOutbox",
    "REPORT_KINDS",
    "STAGE_LABELS",
    "WorkBoard",
    "WorktreeManager",
    "item_stage",
    "item_summary",
    "needs_person",
    "parse_rules",
]
