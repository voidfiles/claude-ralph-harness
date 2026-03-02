"""Tests for the event processing pipeline and end-to-end integration."""
from __future__ import annotations

import json
import sys
from io import StringIO

from claude_ralph_harness.cli import (
    BlockAccumulator,
    Config,
    EventKind,
    RenderState,
    SessionStats,
    TextAccumulator,
    process_event_line,
)

from .conftest import (
    jsonl,
    make_assistant_message,
    make_content_block_stop,
    make_input_json_delta,
    make_message_delta,
    make_message_start,
    make_result,
    make_system_event,
    make_text_block_start,
    make_text_delta,
    make_tool_use_block_start,
    make_user_tool_result,
)


def _run_pipeline(
    lines: list[str],
    config: Config | None = None,
    text_accumulator: TextAccumulator | None = None,
) -> tuple[str, SessionStats]:
    """Run a sequence of JSONL lines through process_event_line, capture stdout."""
    if config is None:
        config = Config()
    stats = SessionStats()
    accumulator = BlockAccumulator()
    rs = RenderState()

    captured = StringIO()
    old_stdout = sys.stdout
    sys.stdout = captured
    try:
        for line in lines:
            process_event_line(line, config, stats, accumulator, rs, text_accumulator)
    finally:
        sys.stdout = old_stdout

    return captured.getvalue(), stats


# ---------------------------------------------------------------------------
# process_event_line: basic
# ---------------------------------------------------------------------------

class TestProcessEventLine:
    def test_empty_line_ignored(self) -> None:
        output, stats = _run_pipeline(["", "   ", "\n"])
        assert output == ""
        assert stats.num_turns == 0

    def test_invalid_json_ignored(self) -> None:
        output, stats = _run_pipeline(["not json\n"])
        assert output == ""

    def test_system_event(self) -> None:
        output, _ = _run_pipeline([jsonl(make_system_event("sess-123"))])
        assert "sess-123" in output


# ---------------------------------------------------------------------------
# Streaming mode: full turn lifecycle
# ---------------------------------------------------------------------------

class TestStreamingPipeline:
    def test_full_text_turn(self) -> None:
        """message_start -> text_block_start -> text_deltas -> block_stop -> message_delta."""
        lines = [
            jsonl(make_message_start(model="claude-sonnet-4-20250514", input_tokens=2000)),
            jsonl(make_text_block_start(index=0)),
            jsonl(make_text_delta("Hello ", index=0)),
            jsonl(make_text_delta("world!", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="end_turn", output_tokens=50)),
        ]
        output, stats = _run_pipeline(lines)

        assert "claude-sonnet-4-20250514" in output
        assert "Hello " in output
        assert "world!" in output
        assert stats.num_turns == 1
        assert stats.total_input_tokens == 2000
        assert stats.total_output_tokens == 50

    def test_tool_use_turn(self) -> None:
        """Tool start -> json input chunks -> block stop -> tool result."""
        lines = [
            jsonl(make_message_start()),
            jsonl(make_tool_use_block_start(name="Bash", tool_id="t1", index=1)),
            jsonl(make_input_json_delta('{"command":', index=1)),
            jsonl(make_input_json_delta(' "ls"}', index=1)),
            jsonl(make_content_block_stop(index=1)),
            jsonl(make_message_delta(stop_reason="tool_use", output_tokens=100)),
            jsonl(make_user_tool_result(tool_use_id="t1", content="file1.py\nfile2.py")),
        ]
        output, stats = _run_pipeline(lines)

        assert "Bash" in output
        assert "ls" in output
        assert "file1.py" in output
        assert stats.tools_used == ["Bash"]

    def test_text_accumulator_collects_prose(self) -> None:
        ta = TextAccumulator()
        lines = [
            jsonl(make_message_start()),
            jsonl(make_text_block_start(index=0)),
            jsonl(make_text_delta("Part 1 ", index=0)),
            jsonl(make_text_delta("Part 2", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta()),
        ]
        _run_pipeline(lines, text_accumulator=ta)
        assert ta.full_text() == "Part 1 Part 2"

    def test_result_event_updates_stats(self) -> None:
        lines = [
            jsonl(make_result(
                input_tokens=9999,
                output_tokens=3333,
                num_turns=5,
                cost_usd=0.05,
            )),
        ]
        _, stats = _run_pipeline(lines)
        assert stats.total_input_tokens == 9999
        assert stats.total_output_tokens == 3333
        assert stats.num_turns == 5


# ---------------------------------------------------------------------------
# Batch mode: assistant messages with content blocks
# ---------------------------------------------------------------------------

class TestBatchPipeline:
    def test_assistant_with_text(self) -> None:
        msg = make_assistant_message(
            model="claude-opus-4-20250514",
            content=[{"type": "text", "text": "Answer is 42"}],
            stop_reason="end_turn",
        )
        output, stats = _run_pipeline([jsonl(msg)])

        assert "claude-opus-4-20250514" in output
        assert "Answer is 42" in output
        assert stats.num_turns == 1
        assert stats.model == "claude-opus-4-20250514"

    def test_assistant_with_tool_use(self) -> None:
        msg = make_assistant_message(
            content=[
                {"type": "text", "text": "Let me check"},
                {
                    "type": "tool_use",
                    "name": "Read",
                    "id": "t1",
                    "input": {"file_path": "/tmp/x"},
                },
            ],
            stop_reason="tool_use",
        )
        output, stats = _run_pipeline([jsonl(msg)])

        assert "Let me check" in output
        assert "Read" in output
        assert "/tmp/x" in output
        assert "Read" in stats.tools_used

    def test_assistant_with_thinking(self) -> None:
        msg = make_assistant_message(
            content=[
                {"type": "thinking", "thinking": "Let me consider..."},
                {"type": "text", "text": "Here's my answer"},
            ],
        )
        output, _ = _run_pipeline([jsonl(msg)])
        assert "thinking..." in output
        assert "Here's my answer" in output

    def test_batch_mode_text_accumulator(self) -> None:
        ta = TextAccumulator()
        msg = make_assistant_message(
            content=[
                {"type": "text", "text": "Hello from batch mode"},
            ],
        )
        _run_pipeline([jsonl(msg)], text_accumulator=ta)
        assert ta.full_text() == "Hello from batch mode"


# ---------------------------------------------------------------------------
# Multi-turn sequences
# ---------------------------------------------------------------------------

class TestMultiTurnPipeline:
    def test_two_turns_streaming(self) -> None:
        lines = [
            # Turn 1
            jsonl(make_message_start(input_tokens=1000)),
            jsonl(make_text_block_start()),
            jsonl(make_text_delta("First turn", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="end_turn", output_tokens=100)),
            # Turn 2
            jsonl(make_message_start(input_tokens=2000)),
            jsonl(make_text_block_start()),
            jsonl(make_text_delta("Second turn", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="end_turn", output_tokens=200)),
        ]
        output, stats = _run_pipeline(lines)
        assert "First turn" in output
        assert "Second turn" in output
        assert stats.num_turns == 2
        assert stats.total_input_tokens == 3000
        assert stats.total_output_tokens == 300

    def test_tool_use_then_text_turn(self) -> None:
        lines = [
            # Turn 1: tool use
            jsonl(make_message_start()),
            jsonl(make_tool_use_block_start(name="Grep", tool_id="t1", index=0)),
            jsonl(make_input_json_delta('{"pattern": "TODO"}', index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="tool_use")),
            # Tool result
            jsonl(make_user_tool_result(tool_use_id="t1", content="found 3 matches")),
            # Turn 2: text response
            jsonl(make_message_start()),
            jsonl(make_text_block_start()),
            jsonl(make_text_delta("Found the TODOs", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="end_turn")),
        ]
        output, stats = _run_pipeline(lines)
        assert "Grep" in output
        assert "TODO" in output
        assert "found 3 matches" in output
        assert "Found the TODOs" in output
        assert stats.tools_used == ["Grep"]

    def test_full_session_with_result(self) -> None:
        """Simulate a complete session: init -> turn -> result."""
        lines = [
            jsonl(make_system_event("sess-full")),
            jsonl(make_message_start(model="sonnet")),
            jsonl(make_text_block_start()),
            jsonl(make_text_delta("Done!", index=0)),
            jsonl(make_content_block_stop(index=0)),
            jsonl(make_message_delta(stop_reason="end_turn", output_tokens=10)),
            jsonl(make_result(
                session_id="sess-full",
                cost_usd=0.001,
                duration_ms=5000,
                num_turns=1,
            )),
        ]
        output, stats = _run_pipeline(lines)
        # Session ID gets truncated to 8 chars in render: "sess-ful"
        assert "sess-ful" in output
        assert "Done!" in output
        assert "[DONE]" in output
        assert "$0.001" in output
