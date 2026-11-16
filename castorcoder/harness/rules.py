"""Written autonomy rules, the basis for proactive work.

dsh-superagent admits inferred work only when it matches a rule the team wrote.
CastorCoder now keeps the same contract: ``auto`` mode is not a blanket
permission; the model must name an enabled rule, and the host validates that the
rule exists, is enabled, covers the requested scope, and (when the rule has
keywords) is supported by the text the model supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_SCOPE_RANK = {"read": 0, "edit": 1, "execute": 2, "full": 3}
_RULE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


@dataclass(frozen=True)
class AutonomyRule:
    id: str
    title: str
    instruction: str
    scope: str = "edit"
    enabled: bool = True
    keywords: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "instruction": self.instruction,
            "scope": self.scope,
            "enabled": self.enabled,
            "keywords": list(self.keywords),
        }

    def applies_to(self, scope: str) -> bool:
        return _SCOPE_RANK.get(str(scope), 1) <= _SCOPE_RANK.get(self.scope, 1)

    def matches_text(self, text: str) -> bool:
        if not self.keywords:
            return True
        lowered = str(text or "").lower()
        return any(keyword.lower() in lowered for keyword in self.keywords)

    @classmethod
    def from_mapping(cls, value: Any) -> AutonomyRule:
        if not isinstance(value, dict):
            raise ValueError("an autonomy rule must be a table")
        rule_id = str(value.get("id") or "").strip().lower()
        if not _RULE_ID.match(rule_id):
            raise ValueError(
                f"rule id '{rule_id}' must be 2-41 lowercase letters, digits, '-' or '_'"
            )
        title = str(value.get("title") or rule_id).strip()
        instruction = str(value.get("instruction") or title).strip()
        scope = str(value.get("scope") or "edit").strip()
        if scope not in _SCOPE_RANK:
            raise ValueError(f"rule '{rule_id}' has invalid scope '{scope}'")
        keywords_value = value.get("keywords") or ()
        if isinstance(keywords_value, str):
            keywords = tuple(
                item.strip() for item in keywords_value.split(",") if item.strip()
            )
        elif isinstance(keywords_value, (list, tuple)):
            keywords = tuple(
                str(item).strip() for item in keywords_value if str(item).strip()
            )
        else:
            raise ValueError(f"rule '{rule_id}' keywords must be a list or string")
        enabled_value = value.get("enabled", True)
        if isinstance(enabled_value, str):
            enabled = enabled_value.strip().lower() in {"1", "true", "yes", "on"}
        else:
            enabled = bool(enabled_value)
        return cls(
            id=rule_id,
            title=title,
            instruction=instruction,
            scope=scope,
            enabled=enabled,
            keywords=keywords,
        )


def parse_rules(value: Any) -> tuple[AutonomyRule, ...]:
    """Parse a config list, rejecting duplicate ids and malformed entries."""

    if value in (None, ""):
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("autonomy_rules must be a list of tables")
    rules: list[AutonomyRule] = []
    seen: set[str] = set()
    for entry in value:
        rule = AutonomyRule.from_mapping(entry)
        if rule.id in seen:
            raise ValueError(f"duplicate autonomy rule id '{rule.id}'")
        seen.add(rule.id)
        rules.append(rule)
    return tuple(rules)
