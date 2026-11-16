"""Branching conversation tree: rewinding, branching, and persistence."""

from __future__ import annotations

from castorcoder.session_tree import SessionTree


def _turn(number: int, suffix: str = "") -> list[dict]:
    label = f"{number}{suffix}"
    return [
        {"role": "user", "content": f"question {label}"},
        {"role": "assistant", "content": f"answer {label}"},
    ]


def _linear(*numbers: int) -> list[dict]:
    messages: list[dict] = []
    for number in numbers:
        messages.extend(_turn(number))
    return messages


def test_record_turn_appends_and_reconstructs():
    tree = SessionTree()
    first = tree.record_turn(_turn(1))
    second = tree.record_turn(_linear(1, 2))

    assert first.parent is None and first.depth == 1
    assert second.parent == "t1" and second.depth == 2
    assert tree.current == "t2"
    assert tree.messages_for("t2") == _linear(1, 2)
    assert [node.id for node in tree.path_to("t2")] == ["t1", "t2"]
    assert second.messages == _turn(2)


def test_rewind_keeps_the_old_continuation_as_a_branch():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    tree.record_turn(_linear(1, 2))
    tree.record_turn(_linear(1, 2, 3))

    assert tree.rewind("t1") == _turn(1)
    branch = tree.record_turn(_turn(1) + _turn(2, "b"))

    assert branch.parent == "t1"
    assert tree.current == branch.id
    assert tree.messages_for("t3") == _linear(1, 2, 3)
    assert tree.messages_for(branch.id)[-2:] == _turn(2, "b")
    assert len(tree) == 4
    assert len(tree.leaves()) == 2


def test_rewind_to_an_old_leaf_and_branch_again():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    tree.record_turn(_linear(1, 2))
    old = tree.record_turn(_linear(1, 2, 3))

    tree.rewind("t1")
    tree.record_turn(_turn(1) + _turn(2, "b"))

    assert tree.rewind(old.id) == _linear(1, 2, 3)
    extended = tree.record_turn(_linear(1, 2, 3, 4))
    assert extended.parent == old.id
    assert tree.messages_for(extended.id) == _linear(1, 2, 3, 4)
    assert len(tree.leaves()) == 2


def test_from_messages_synthesises_a_linear_tree():
    messages = _linear(1, 2, 3)
    tree = SessionTree.from_messages(messages)

    assert len(tree) == 3
    assert tree.current == "t3"
    assert tree.messages_for("t2") == _linear(1, 2)
    assert tree.rewind("t1") == _turn(1)


def test_from_messages_handles_a_leading_system_message():
    messages = [{"role": "system", "content": "preamble"}] + _linear(1)
    tree = SessionTree.from_messages(messages)

    assert len(tree) == 1
    assert tree.messages_for(tree.current) == messages


def test_round_trip_preserves_branches_and_current():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    tree.record_turn(_linear(1, 2))
    tree.record_turn(_linear(1, 2, 3))
    tree.rewind("t1")
    tree.record_turn(_turn(1) + _turn(2, "b"))

    restored = SessionTree.from_dict(tree.to_dict())

    assert restored.current == tree.current
    assert set(restored.nodes) == set(tree.nodes)
    for node_id in tree.nodes:
        assert restored.messages_for(node_id) == tree.messages_for(node_id)
    extended = restored.record_turn(tree.messages_for(restored.current) + _turn(3, "b"))
    assert extended.id == "t5"


def test_compaction_rewrites_current_without_corrupting_descendants():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    tree.record_turn(_linear(1, 2))
    tree.record_turn(_linear(1, 2, 3))
    old_leaf = tree.messages_for("t3")

    tree.rewind("t2")
    compacted = [
        {"role": "assistant", "content": "summary of turns 1-2"},
        {"role": "user", "content": "question 3"},
        {"role": "assistant", "content": "answer 3"},
    ]
    assert tree.replace_current(compacted)

    assert tree.messages_for("t2") == compacted
    # The old continuation was materialised before the rewrite.
    assert tree.messages_for("t3") == old_leaf
    next_turn = tree.record_turn(compacted + _turn(4))
    assert tree.messages_for(next_turn.id) == compacted + _turn(4)


def test_a_full_snapshot_is_used_when_history_was_rewritten():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    rewritten = [{"role": "user", "content": "fresh start"}, {"role": "assistant", "content": "ok"}]
    node = tree.record_turn(rewritten)

    assert node.base is True
    assert node.parent == "t1"
    assert tree.messages_for(node.id) == rewritten


def test_display_rows_and_find():
    tree = SessionTree()
    tree.record_turn(_turn(1))
    tree.record_turn(_linear(1, 2))
    tree.rewind("t1")
    tree.record_turn(_turn(1) + _turn(2, "b"))

    rows = tree.display_rows()
    assert [row["id"] for row in rows] == ["t1", "t2", "t3"]
    assert [row["index"] for row in rows] == [1, 2, 3]
    assert rows[-1]["current"] is True
    assert rows[1]["prefix"].startswith("├─")
    assert tree.find("3").id == "t3"
    assert tree.find("t2").id == "t2"
    assert tree.find("missing") is None


def test_unknown_rewind_and_empty_tree_are_safe():
    tree = SessionTree()
    assert tree.rewind("t9") is None
    assert tree.messages_for("t9") == []
    assert tree.current is None
    assert tree.display_rows() == []

    tree.record_turn(_turn(1))
    assert tree.go_to_start() == []
    assert tree.current is None
    new_root = tree.record_turn(_turn(9))
    assert new_root.parent is None
    assert len(tree.roots()) == 2


def test_invalid_persisted_tree_falls_back_to_empty():
    for value in (None, [], {}, {"nodes": []}, {"nodes": {"t1": {"messages": "no"}}}):
        tree = SessionTree.from_dict(value)
        assert tree.empty


def test_orphaned_nodes_are_dropped_on_load():
    payload = {
        "current": "t2",
        "nodes": {
            "t1": {"id": "t1", "parent": "missing", "messages": _turn(1)},
            "t2": {"id": "t2", "parent": "t1", "messages": _turn(2)},
        },
    }
    tree = SessionTree.from_dict(payload)

    assert tree.empty
