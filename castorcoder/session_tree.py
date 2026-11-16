"""Branching conversation history for one session.

A flat message list cannot represent "go back to turn 2 and try a different
follow-up while keeping the old turns".  This module stores the conversation as
a tree:

* every completed turn is a :class:`TreeNode`;
* a node keeps only the messages that turn added (its *delta*), so a long
  conversation is not duplicated once per turn;
* rewinding selects an earlier node and rebuilds the messages along the path
  from the root to that node;
* asking a new question from a rewound node creates a *sibling* of the old
  continuation, which is how a branch is preserved.

If the live message list no longer starts with the parent's history (for
example because the context was compacted), the new node stores a full
snapshot and is marked ``base``.  Path reconstruction then restarts from that
snapshot instead of concatenating its ancestors.  Rewinding *before* such a
node still restores the uncompacted detail.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field
from typing import Any

_NODE_ID = re.compile(r"^t(\d+)$")
TREE_VERSION = 1
_PREVIEW_LIMIT = 120


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(item.get("text") or "")
            for item in content
            if isinstance(item, dict)
        ]
        return " ".join(parts)
    return ""


def _prompt_preview(messages: list[dict], prompt: str = "") -> str:
    text = _text(prompt)
    if not text:
        for message in reversed(messages):
            if message.get("role") == "user":
                text = _text(_message_text(message))
                if text:
                    break
    return text[:_PREVIEW_LIMIT]


@dataclass
class TreeNode:
    """One completed turn, stored as the messages it added."""

    id: str
    parent: str | None
    depth: int
    messages: list[dict] = field(default_factory=list)
    preview: str = ""
    created_at: str = ""
    source: str = "user"
    # ``messages`` is a full snapshot rather than an append to the parent.
    base: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent": self.parent,
            "depth": self.depth,
            "messages": copy.deepcopy(self.messages),
            "preview": self.preview,
            "created_at": self.created_at,
            "source": self.source,
            "base": self.base,
        }

    @classmethod
    def from_dict(cls, node_id: str, value: Any) -> TreeNode | None:
        if not isinstance(value, dict):
            return None
        messages = value.get("messages")
        if not isinstance(messages, list):
            return None
        cleaned = [copy.deepcopy(item) for item in messages if isinstance(item, dict)]
        if not cleaned:
            return None
        parent = value.get("parent")
        parent = str(parent) if isinstance(parent, str) and parent else None
        try:
            depth = max(1, int(value.get("depth") or 1))
        except (TypeError, ValueError):
            depth = 1
        return cls(
            id=str(value.get("id") or node_id),
            parent=parent,
            depth=depth,
            messages=cleaned,
            preview=str(value.get("preview") or _prompt_preview(cleaned))[:_PREVIEW_LIMIT],
            created_at=str(value.get("created_at") or ""),
            source=str(value.get("source") or "user"),
            base=bool(value.get("base")),
        )


class SessionTree:
    """A persistent tree of conversation turns."""

    def __init__(
        self,
        nodes: dict[str, TreeNode] | None = None,
        current: str | None = None,
    ) -> None:
        self.nodes: dict[str, TreeNode] = dict(nodes or {})
        self.current = current if current in self.nodes else None
        self._next_index = self._compute_next_index()

    # ------------------------------------------------------------------
    # Basic state
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.nodes)

    def __bool__(self) -> bool:
        return bool(self.nodes)

    @property
    def empty(self) -> bool:
        return not self.nodes

    @property
    def current_node(self) -> TreeNode | None:
        return self.nodes.get(self.current) if self.current else None

    def _compute_next_index(self) -> int:
        highest = 0
        for node_id in self.nodes:
            match = _NODE_ID.match(node_id)
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    def clear(self) -> None:
        self.nodes.clear()
        self.current = None
        self._next_index = 1

    def children(self, node_id: str | None) -> list[TreeNode]:
        items = [node for node in self.nodes.values() if node.parent == node_id]
        return sorted(items, key=lambda node: (node.created_at, node.id))

    def roots(self) -> list[TreeNode]:
        return self.children(None)

    def leaves(self) -> list[TreeNode]:
        parents = {node.parent for node in self.nodes.values() if node.parent}
        return [node for node in self.nodes.values() if node.id not in parents]

    def path_to(self, node_id: str) -> list[TreeNode]:
        """Root -> node chain, or ``[]`` when the id is unknown or cyclic."""

        chain: list[TreeNode] = []
        seen: set[str] = set()
        current = node_id
        while current:
            if current in seen or current not in self.nodes:
                return []
            seen.add(current)
            node = self.nodes[current]
            chain.append(node)
            current = node.parent
        chain.reverse()
        return chain

    def messages_for(self, node_id: str | None) -> list[dict]:
        """Rebuild the full message list for a node."""

        if not node_id:
            return []
        chain = self.path_to(node_id)
        if not chain:
            return []
        buffer: list[dict] = []
        for node in chain:
            if node.base:
                buffer = list(node.messages)
            else:
                buffer.extend(node.messages)
        return copy.deepcopy(buffer)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def _append(
        self,
        delta: list[dict],
        *,
        parent_id: str | None,
        prompt: str,
        source: str,
        base: bool,
        created_at: str | None = None,
    ) -> TreeNode:
        parent = self.nodes.get(parent_id) if parent_id else None
        node_id = f"t{self._next_index}"
        self._next_index += 1
        node = TreeNode(
            id=node_id,
            parent=parent.id if parent else None,
            depth=(parent.depth + 1) if parent else 1,
            messages=copy.deepcopy(delta),
            preview=_prompt_preview(delta, prompt),
            created_at=created_at or time.strftime("%Y-%m-%d %H:%M:%S"),
            source=source,
            base=base,
        )
        self.nodes[node_id] = node
        return node

    def record_turn(
        self,
        messages: list[dict],
        *,
        prompt: str = "",
        source: str = "user",
        created_at: str | None = None,
    ) -> TreeNode | None:
        """Append one completed turn as a child of the current node."""

        snapshot = copy.deepcopy(list(messages or []))
        parent = self.current_node
        parent_messages = self.messages_for(parent.id) if parent else []
        if parent_messages and snapshot[: len(parent_messages)] == parent_messages:
            delta = snapshot[len(parent_messages) :]
            base = False
        else:
            # The caller compacted or otherwise rewrote history, so this turn
            # cannot be expressed as a suffix of the parent.
            delta = snapshot
            base = True
        if not delta:
            # Nothing changed: do not create an empty node.
            return parent
        node = self._append(
            delta,
            parent_id=parent.id if parent else None,
            prompt=prompt,
            source=source,
            base=base,
            created_at=created_at,
        )
        self.current = node.id
        return node

    def replace_current(self, messages: list[dict]) -> bool:
        """Rewrite the current node as a compacted full snapshot.

        Existing descendants are materialised first, so branches recorded
        before the rewrite keep their original content instead of silently
        inheriting the compacted prefix.
        """

        node = self.current_node
        if node is None:
            return False
        for descendant in self._descendants(node.id):
            rebuilt = self.messages_for(descendant.id)
            descendant.messages = rebuilt
            descendant.base = True
        node.messages = copy.deepcopy(list(messages or []))
        node.base = True
        return True

    def _descendants(self, node_id: str) -> list[TreeNode]:
        found: list[TreeNode] = []
        stack = [node_id]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            for child in self.children(current):
                found.append(child)
                stack.append(child.id)
        return found

    def rewind(self, node_id: str) -> list[dict] | None:
        """Select a node and return its reconstructed messages."""

        if node_id not in self.nodes:
            return None
        self.current = node_id
        return self.messages_for(node_id)

    def go_to_start(self) -> list[dict]:
        """Detach from the history; the next turn starts a new root."""

        self.current = None
        return []

    # ------------------------------------------------------------------
    # Presentation and persistence
    # ------------------------------------------------------------------

    def display_rows(self, *, current: str | None = None) -> list[dict]:
        """Depth-first rows with ASCII branch prefixes, for ``/tree``.

        Iterative on purpose: a long linear conversation must not hit the
        Python recursion limit.
        """

        active = current if current is not None else self.current
        rows: list[dict] = []
        roots = self.roots()
        stack: list[tuple[TreeNode, str, bool, bool]] = [
            (root, "", position == len(roots) - 1, True)
            for position, root in enumerate(roots)
        ]
        stack.reverse()
        while stack:
            node, prefix, is_last, is_root = stack.pop()
            connector = "" if is_root else ("└─ " if is_last else "├─ ")
            rows.append(
                {
                    "id": node.id,
                    "index": len(rows) + 1,
                    "prefix": prefix + connector,
                    "depth": node.depth,
                    "preview": node.preview,
                    "messages": len(self.messages_for(node.id)),
                    "created_at": node.created_at,
                    "source": node.source,
                    "current": node.id == active,
                    "branches": len(self.children(node.id)),
                }
            )
            child_prefix = prefix if is_root else prefix + (
                "   " if is_last else "│  "
            )
            children = self.children(node.id)
            for position in range(len(children) - 1, -1, -1):
                stack.append(
                    (
                        children[position],
                        child_prefix,
                        position == len(children) - 1,
                        False,
                    )
                )
        return rows

    def find(self, reference: str) -> TreeNode | None:
        """Resolve ``t3``, ``3`` (display index) or a display label."""

        ref = str(reference or "").strip()
        if not ref:
            return None
        if ref in self.nodes:
            return self.nodes[ref]
        if ref.isdigit():
            index = int(ref)
            for row in self.display_rows():
                if row["index"] == index:
                    return self.nodes.get(row["id"])
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "nodes": len(self.nodes),
            "branches": len(self.leaves()),
            "current": self.current,
            "messages": len(self.messages_for(self.current)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": TREE_VERSION,
            "current": self.current,
            "next": self._next_index,
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
        }

    @classmethod
    def from_dict(cls, value: Any) -> SessionTree:
        if not isinstance(value, dict):
            return cls()
        raw_nodes = value.get("nodes")
        if not isinstance(raw_nodes, dict):
            return cls()
        nodes: dict[str, TreeNode] = {}
        for node_id, raw in raw_nodes.items():
            node = TreeNode.from_dict(str(node_id), raw)
            if node is not None:
                nodes[node.id] = node
        # Drop nodes whose parent disappeared instead of leaving a dangling
        # chain that can never be rendered.
        changed = True
        while changed:
            changed = False
            for node_id, node in list(nodes.items()):
                if node.parent and node.parent not in nodes:
                    nodes.pop(node_id, None)
                    changed = True
        current = value.get("current")
        tree = cls(nodes, current if isinstance(current, str) else None)
        try:
            stored_next = int(value.get("next") or 0)
        except (TypeError, ValueError):
            stored_next = 0
        tree._next_index = max(tree._next_index, stored_next)
        return tree

    @classmethod
    def from_messages(cls, messages: list[dict] | None) -> SessionTree:
        """Synthesise a linear tree from a flat session (schema 1/2 files)."""

        messages = list(messages or [])
        tree = cls()
        starts = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]
        if not starts:
            return tree
        parent_id: str | None = None
        for position, start in enumerate(starts):
            begin = 0 if position == 0 else start
            end = starts[position + 1] if position + 1 < len(starts) else len(messages)
            chunk = messages[begin:end]
            node = tree._append(
                chunk,
                parent_id=parent_id,
                prompt=_message_text(chunk[0]),
                source="user",
                base=False,
            )
            parent_id = node.id
        tree.current = parent_id
        return tree
