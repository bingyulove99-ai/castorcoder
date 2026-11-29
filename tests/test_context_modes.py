"""Static vs dynamic context compaction tests."""

from __future__ import annotations

from castorcoder.context import ContextManager, estimate_tokens
from castorcoder.llm import LLMResponse


class SummaryLLM:
    model = "summary"
    total_prompt_tokens = 0
    total_completion_tokens = 0

    def __init__(self) -> None:
        self.prompts: list[str] = []

    @property
    def estimated_cost(self):
        return None

    def chat(self, messages, tools=None, on_token=None):
        self.prompts.append(str(messages[-1]["content"]))
        return LLMResponse(content=f"summary-{len(self.prompts)}")


def _history(pairs: int, size: int = 1_500) -> list[dict]:
    messages: list[dict] = []
    for index in range(pairs):
        messages.append({"role": "user", "content": f"request {index} " + "u" * size})
        messages.append(
            {"role": "assistant", "content": f"answer {index} " + "a" * size}
        )
    return messages


def test_static_is_the_default_mode():
    context = ContextManager(max_tokens=10_000)
    assert context.mode == "static"
    assert "static" in context.describe()
    assert context.set_mode("dynamic") == "dynamic"
    assert "dynamic" in context.describe()
    try:
        context.set_mode("turbo")
    except ValueError as exc:
        assert "mode" in str(exc)
    else:
        raise AssertionError("unknown compaction mode was accepted")


def test_dynamic_waits_for_its_budget_watermark():
    context = ContextManager(max_tokens=100_000, mode="dynamic")
    messages = [
        {"role": "user", "content": "short task"},
        {"role": "assistant", "content": "short answer"},
    ]
    assert context.maybe_compress(messages, SummaryLLM()) is False
    assert messages[0]["content"] == "short task"


def test_dynamic_compacts_with_a_rolling_summary():
    llm = SummaryLLM()
    context = ContextManager(max_tokens=4_000, mode="dynamic")
    messages = _history(10)
    before = estimate_tokens(messages)

    assert context.maybe_compress(messages, llm)
    first_prompt = llm.prompts[0]
    assert "Newly evicted messages" in first_prompt
    assert str(messages[0]["content"]).startswith("[Dynamic context compacted]")
    assert "Rolling summary:\nsummary-1" in str(messages[0]["content"])
    assert "Original task:" in str(messages[0]["content"])
    assert estimate_tokens(messages) < before
    assert context.last_strategy in {"rolling_summary", "budgeted_tool_shrink"}
    assert context.compactions >= 1

    # Grow the conversation again.  The second compaction must merge the
    # earlier summary instead of resummarising from scratch.
    messages.extend(_history(10))
    assert context.maybe_compress(messages, llm)
    assert "Previous summary:\nsummary-1" in llm.prompts[-1]
    assert "summary-2" in str(messages[0]["content"])


def test_dynamic_shrinks_tool_output_before_summarising():
    context = ContextManager(max_tokens=4_000, mode="dynamic")
    messages = [
        {"role": "user", "content": "inspect the logs"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "x\n" * 2_000},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "b"}]},
        {"role": "tool", "tool_call_id": "b", "content": "y\n" * 2_000},
        {"role": "assistant", "content": "newest result stays whole"},
    ]
    assert context.maybe_compress(messages, SummaryLLM())
    assert context.last_strategy == "budgeted_tool_shrink"
    assert len(messages) == 6
    assert len(messages[2]["content"]) < 4_000
    # The newest round is never touched.
    assert messages[5]["content"] == "newest result stays whole"


def test_dynamic_force_compress_keeps_the_requested_tail():
    context = ContextManager(max_tokens=100_000, mode="dynamic")
    messages = []
    for index in range(20):
        messages.append({"role": "user", "content": f"message {index}"})
        messages.append({"role": "assistant", "content": f"answer {index}"})
    assert context.force_compress(messages, SummaryLLM(), keep_recent=6)
    assert len(messages) == 8
    assert messages[-1]["content"] == "answer 19"


def test_dynamic_falls_back_when_the_summary_model_fails():
    class BrokenLLM:
        model = "broken"

        @property
        def estimated_cost(self):
            return None

        def chat(self, *args, **kwargs):
            raise RuntimeError("summary unavailable")

    context = ContextManager(max_tokens=4_000, mode="dynamic")
    messages = [
        {"role": "user", "content": "fix app.py error in parser.py " + "x" * 2_000},
        {"role": "assistant", "content": "reading"},
    ] + _history(8)
    assert context.maybe_compress(messages, BrokenLLM())
    summary = str(messages[0]["content"])
    assert "Rolling summary:" in summary
    assert "app.py" in summary or "parser.py" in summary or "error" in summary


def test_static_fallbacks_cover_short_inputs_and_broken_summaries():
    class BrokenLLM:
        @property
        def estimated_cost(self):
            return None

        def chat(self, *args, **kwargs):
            raise RuntimeError("no model")

    # A single long line has no useful head/tail split.
    context = ContextManager(max_tokens=3_000)
    messages = [{"role": "tool", "tool_call_id": "t", "content": "x" * 2_000}]
    assert context._snip_tool_outputs(messages) is False

    # Too little history to summarise.
    short = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}]
    assert context.force_compress(short, BrokenLLM(), keep_recent=4) is False

    # A model failure falls back to extraction, not an exception.
    broken = _history(10)
    assert context.force_compress(broken, BrokenLLM(), keep_recent=4)
    assert "[Context compressed" in str(broken[0]["content"])


def test_dynamic_resumes_from_a_persisted_summary_marker():
    context = ContextManager(max_tokens=4_000, mode="dynamic")
    messages = [{
        "role": "user",
        "content": (
            "[Dynamic context compacted]\n"
            "Original task: build the parser\n\n"
            "Rolling summary:\n"
            "The parser reads config files and warns on unknown keys.\n\n"
            "Older turns were summarised incrementally."
        ),
    }] + _history(8)
    llm = SummaryLLM()
    assert context.maybe_compress(messages, llm)
    assert "Previous summary" in llm.prompts[-1]
    assert "parser reads config" in llm.prompts[-1]


def test_dynamic_merges_a_static_summary_and_snips_short_histories():
    context = ContextManager(max_tokens=4_000, mode="dynamic")
    messages = [{
        "role": "user",
        "content": "[Context compressed - conversation summary]\nold static summary",
    }] + _history(8)
    llm = SummaryLLM()
    assert context.maybe_compress(messages, llm)
    assert "Previous summary:\nold static summary" in llm.prompts[-1]

    short = ContextManager(max_tokens=2_000, mode="dynamic")
    tiny = [
        {"role": "user", "content": "inspect"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "x\n" * 2_000},
    ]
    assert short.maybe_compress(tiny, SummaryLLM())
    assert len(tiny) == 3
    assert short.last_strategy == "tool_snip"


def test_dynamic_calibrates_against_reported_usage():
    context = ContextManager(max_tokens=10_000, mode="dynamic")
    messages = [{"role": "user", "content": "x" * 300}]
    raw = estimate_tokens(messages)
    before = context.estimated_tokens(messages)
    context.observe_usage(raw * 2, messages)
    assert context.calibration > 1.0
    assert context.estimated_tokens(messages) > before

    # Static mode deliberately ignores the calibration.
    static = ContextManager(max_tokens=10_000)
    static.observe_usage(raw * 3, messages)
    assert static.estimated_tokens(messages) == raw
