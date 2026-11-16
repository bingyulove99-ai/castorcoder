"""Autonomy policy: what the harness may start without an explicit request.

The dsh-superagent prototype separates *strength* (explicit request vs inferred
candidate) from the accept mode, and requires an inferred candidate to match a
rule the team wrote.  CastorCoder keeps the same vocabulary:

* ``explicit`` - the user asked for it in this turn; always admitted;
* ``inferred`` - the model proposed it; it is admitted only in ``auto`` mode
  when it names an enabled rule that covers its scope and matches its text;
  ``observe`` records it as ``observed``; ``off`` refuses it.

The scope is recorded in the item's mandate and enforced by the tool executor
for the active work item.  It is not a second sandbox: the workspace and
permission policy remain the hard boundary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .rules import AutonomyRule, parse_rules

MODES = ("off", "observe", "auto")
SCOPES = ("read", "edit", "execute", "full")

SCOPE_SUMMARY = {
    "read": "inspect and explain only; do not modify files or run commands",
    "edit": "modify files and run focused verification commands",
    "execute": "edit files plus longer builds, tests and scripts",
    "full": "the whole workspace, including dependency and environment changes",
}


@dataclass
class HarnessPolicy:
    mode: str = "observe"
    scope: str = "edit"
    rules: tuple[AutonomyRule, ...] = field(default_factory=tuple)
    max_open: int = 8

    def __post_init__(self) -> None:
        self.mode = self.mode if self.mode in MODES else "observe"
        self.scope = self.scope if self.scope in SCOPES else "edit"
        self.max_open = max(1, int(self.max_open))
        self.rules = tuple(self.rules)

    @classmethod
    def from_config(
        cls,
        *,
        mode: str = "observe",
        scope: str = "edit",
        rules: Any = (),
        max_open: int = 8,
    ) -> HarnessPolicy:
        return cls(
            mode=mode,
            scope=scope,
            rules=parse_rules(rules),
            max_open=max_open,
        )

    @property
    def version(self) -> str:
        payload = json.dumps(
            {
                "mode": self.mode,
                "scope": self.scope,
                "rules": [rule.as_dict() for rule in self.rules],
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
        return f"harness-{digest}"

    def enabled_rules(self) -> tuple[AutonomyRule, ...]:
        return tuple(rule for rule in self.rules if rule.enabled)

    def rule_map(self) -> dict[str, AutonomyRule]:
        return {rule.id: rule for rule in self.rules}

    def select_rules(
        self,
        rule_ids: list[str] | tuple[str, ...] | None,
        text: str,
        work_scope: str | None = None,
    ) -> tuple[list[AutonomyRule], str]:
        """Return matching rules or an explanation of the first refusal."""

        scope = work_scope or self.scope
        known = self.rule_map()
        if isinstance(rule_ids, str):
            rule_ids = [rule_ids]
        wanted = [str(item).strip() for item in (rule_ids or []) if str(item).strip()]
        if wanted:
            selected: list[AutonomyRule] = []
            for rule_id in wanted:
                rule = known.get(rule_id)
                if rule is None:
                    return [], f"unknown autonomy rule '{rule_id}'"
                if not rule.enabled:
                    return [], f"autonomy rule '{rule_id}' is disabled"
                if not rule.applies_to(scope):
                    return [], (
                        f"autonomy rule '{rule_id}' grants {rule.scope}, "
                        f"which does not cover {scope}"
                    )
                if not rule.matches_text(text):
                    return [], (
                        f"autonomy rule '{rule_id}' does not match the supplied text"
                    )
                selected.append(rule)
            return selected, ""
        selected = [
            rule
            for rule in self.enabled_rules()
            if rule.applies_to(scope) and rule.matches_text(text)
        ]
        if selected:
            return selected, ""
        return [], "no enabled autonomy rule matches this work"

    def evaluate(
        self,
        strength: str,
        *,
        rule_ids: list[str] | tuple[str, ...] | None = None,
        text: str = "",
        work_scope: str | None = None,
    ) -> dict[str, Any]:
        """Return ``outcome``, ``reason`` and the matched rule ids."""

        if strength == "explicit":
            return {
                "outcome": "admitted",
                "reason": "explicit user request",
                "rules": list(rule_ids or []),
            }
        if self.mode == "off":
            return {
                "outcome": "refused",
                "reason": "autonomy mode is off",
                "rules": [],
            }
        matched, error = self.select_rules(rule_ids, text, work_scope)
        if error:
            return {
                "outcome": "ignored" if self.mode == "observe" else "refused",
                "reason": error,
                "rules": [],
            }
        if self.mode == "observe":
            return {
                "outcome": "observed",
                "reason": "observed; a person must accept it",
                "rules": [rule.id for rule in matched],
            }
        return {
            "outcome": "admitted",
            "reason": "matched " + ", ".join(rule.id for rule in matched),
            "rules": [rule.id for rule in matched],
        }

    def admission(
        self,
        strength: str,
        *,
        rule_ids: list[str] | tuple[str, ...] | None = None,
        text: str = "",
        work_scope: str | None = None,
    ) -> str:
        """Compatibility helper returning only the outcome."""

        return str(
            self.evaluate(
                strength,
                rule_ids=rule_ids,
                text=text,
                work_scope=work_scope,
            )["outcome"]
        )

    def rule_basis_holds(self, item: dict[str, Any]) -> tuple[bool, str]:
        """Check the written-rule basis without requiring ``auto`` mode.

        A person accepting an observed proposal is itself an explicit decision,
        so the mode alone must not invalidate it; the rule basis still has to
        exist, be enabled, cover the scope and match the text.
        """

        if str(item.get("strength") or "explicit") != "inferred":
            return True, ""
        text = " ".join(
            str(item.get(key) or "") for key in ("title", "objective")
        )
        matched, error = self.select_rules(
            item.get("rules") or [],
            text,
            str(item.get("scope") or self.scope),
        )
        if error:
            return False, error
        if not matched:
            return False, "no enabled autonomy rule matches this work"
        return True, ""

    def revalidate(self, item: dict[str, Any]) -> tuple[bool, str]:
        """Check whether an existing inferred mandate still holds on resume.

        An inferred mandate accepted by a person remains person-authorized as
        long as its rule basis holds; one that was auto-admitted also needs the
        current mode to remain ``auto``.
        """

        if str(item.get("strength") or "explicit") != "inferred":
            return True, ""
        if item.get("accepted_at"):
            return self.rule_basis_holds(item)
        if self.mode != "auto":
            return False, f"policy mode is {self.mode}, not auto"
        return self.rule_basis_holds(item)

    def describe(self) -> str:
        enabled = self.enabled_rules()
        rule_text = ", ".join(rule.id for rule in enabled) or "none"
        return (
            f"mode={self.mode}, default scope={self.scope}, "
            f"rules={rule_text}, version={self.version}"
        )

    def scope_note(self) -> str:
        return f"{self.scope}: {SCOPE_SUMMARY.get(self.scope, self.scope)}"
