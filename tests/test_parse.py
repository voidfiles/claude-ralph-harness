"""Tests for the protocol translation layer (parse_line and friends)."""
from __future__ import annotations

import json

import pytest

from claude_ralph_harness.cli import (
    EventKind,
    StreamEvent,
    ToolKind,
    parse_line,
    unpack_assistant_content,
)

from .conftest import (
    make_assistant_message,
    make_content_block_stop,
    make_input_json_delta,
    make_message_delta,
    make_message_start,
    make_result,
    make_system_event,
    make_text_block_start,
    make_text_delta,
    make_thinking_block_start,
    make_thinking_delta,
    make_tool_use_block_start,
    make_user_tool_result,
)


# ---------------------------------------------------------------------------
# parse_line: basic edge cases
# ---------------------------------------------------------------------------

class TestParseLineEdgeCases:
    def test_empty_string_returns_none(self) -> None:
        assert parse_line("") is None

    def test_invalid_json_returns_none(self) -> None:
        assert parse_line("not json at all") is None

    def test_json_array_returns_none(self) -> None:
        assert parse_line("[1, 2, 3]") is None

    def test_json_number_returns_none(self) -> None:
        assert parse_line("42") is None

    def test_unknown_type_returns_none_without_verbose(self) -> None:
        assert parse_line(json.dumps({"type": "banana"})) is None

    def test_unknown_type_returns_event_with_verbose(self) -> None:
        event = parse_line(json.dumps({"type": "banana"}), verbose=True)
        assert event is not None
        assert event.kind == EventKind.UNKNOWN
        assert event.raw == {"type": "banana"}

    def test_missing_type_returns_none(self) -> None:
        assert parse_line(json.dumps({"foo": "bar"})) is None


# ---------------------------------------------------------------------------
# parse_line: system event
# ---------------------------------------------------------------------------

class TestParseSystem:
    def test_system_event(self) -> None:
        event = parse_line(json.dumps(make_system_event("sess-xyz")))
        assert event is not None
        assert event.kind == EventKind.INIT
        assert event.session_id == "sess-xyz"
        assert event.raw is None  # not verbose

    def test_system_event_verbose_stashes_raw(self) -> None:
        raw = make_system_event("sess-xyz")
        event = parse_line(json.dumps(raw), verbose=True)
        assert event is not None
        assert event.raw == raw


# ---------------------------------------------------------------------------
# parse_line: stream_event (streaming mode)
# ---------------------------------------------------------------------------

class TestParseStreamEvent:
    def test_message_start(self) -> None:
        raw = make_message_start(
            model="claude-opus-4-20250514",
            input_tokens=3000,
            cache_read=500,
            cache_write=200,
        )
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.kind == EventKind.TURN_START
        assert event.model == "claude-opus-4-20250514"
        assert event.input_tokens == 3000
        assert event.cache_read_tokens == 500
        assert event.cache_write_tokens == 200

    def test_text_block_start(self) -> None:
        event = parse_line(json.dumps(make_text_block_start(index=2)))
        assert event is not None
        assert event.kind == EventKind.PROSE
        assert event.text == ""
        assert event.block_index == 2

    def test_thinking_block_start(self) -> None:
        event = parse_line(json.dumps(make_thinking_block_start(index=0)))
        assert event is not None
        assert event.kind == EventKind.THINKING
        assert event.text == ""

    def test_tool_use_block_start(self) -> None:
        event = parse_line(json.dumps(
            make_tool_use_block_start(name="Bash", tool_id="tool_99", index=3),
        ))
        assert event is not None
        assert event.kind == EventKind.TOOL_START
        assert event.tool_kind == ToolKind.BASH
        assert event.tool_id == "tool_99"
        assert event.tool_name == "Bash"
        assert event.block_index == 3

    def test_tool_use_unknown_tool_name(self) -> None:
        event = parse_line(json.dumps(
            make_tool_use_block_start(name="FutureTool", tool_id="t1", index=0),
        ))
        assert event is not None
        assert event.tool_kind == ToolKind.OTHER
        assert event.tool_name == "FutureTool"

    def test_text_delta(self) -> None:
        event = parse_line(json.dumps(make_text_delta("Hello ", index=0)))
        assert event is not None
        assert event.kind == EventKind.PROSE
        assert event.text == "Hello "

    def test_thinking_delta(self) -> None:
        event = parse_line(json.dumps(make_thinking_delta("Let me think...", index=0)))
        assert event is not None
        assert event.kind == EventKind.THINKING
        assert event.text == "Let me think..."

    def test_input_json_delta(self) -> None:
        event = parse_line(json.dumps(make_input_json_delta('{"file', index=2)))
        assert event is not None
        assert event.kind == EventKind.TOOL_INPUT_CHUNK
        assert event.tool_input_chunk == '{"file'

    def test_signature_delta_ignored(self) -> None:
        raw = {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "signature_delta", "signature": "abc"},
            },
        }
        assert parse_line(json.dumps(raw)) is None

    def test_content_block_stop(self) -> None:
        event = parse_line(json.dumps(make_content_block_stop(index=5)))
        assert event is not None
        assert event.kind == EventKind.TOOL_END
        assert event.block_index == 5

    def test_message_delta(self) -> None:
        event = parse_line(json.dumps(
            make_message_delta(stop_reason="tool_use", output_tokens=800),
        ))
        assert event is not None
        assert event.kind == EventKind.TURN_END
        assert event.stop_reason == "tool_use"
        assert event.output_tokens == 800

    def test_message_stop_ignored(self) -> None:
        raw = {"type": "stream_event", "event": {"type": "message_stop"}}
        assert parse_line(json.dumps(raw)) is None

    def test_ping_ignored(self) -> None:
        raw = {"type": "stream_event", "event": {"type": "ping"}}
        assert parse_line(json.dumps(raw)) is None

    def test_unknown_stream_event_ignored_without_verbose(self) -> None:
        raw = {"type": "stream_event", "event": {"type": "something_new"}}
        assert parse_line(json.dumps(raw)) is None

    def test_unknown_stream_event_emitted_with_verbose(self) -> None:
        raw = {"type": "stream_event", "event": {"type": "something_new"}}
        event = parse_line(json.dumps(raw), verbose=True)
        assert event is not None
        assert event.kind == EventKind.UNKNOWN

    def test_unknown_content_block_type_returns_none(self) -> None:
        raw = {
            "type": "stream_event",
            "event": {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "image"},
            },
        }
        assert parse_line(json.dumps(raw)) is None


# ---------------------------------------------------------------------------
# parse_line: assistant (batch/outer-layer)
# ---------------------------------------------------------------------------

class TestParseAssistant:
    def test_basic_assistant_message(self) -> None:
        raw = make_assistant_message(model="claude-sonnet-4-20250514")
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.kind == EventKind.TURN_START
        assert event.model == "claude-sonnet-4-20250514"
        assert event.input_tokens == 1000
        assert event.output_tokens == 200
        assert event.stop_reason == "end_turn"
        # raw contains the inner message dict for content unpacking
        assert event.raw is not None
        assert "content" in event.raw

    def test_assistant_with_empty_message_returns_none(self) -> None:
        raw = {"type": "assistant", "message": {}}
        assert parse_line(json.dumps(raw)) is None


# ---------------------------------------------------------------------------
# parse_line: user (tool results)
# ---------------------------------------------------------------------------

class TestParseUser:
    def test_tool_result_string_content(self) -> None:
        raw = make_user_tool_result(
            tool_use_id="tool_42",
            content="some file content",
        )
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.kind == EventKind.TOOL_RESULT
        assert event.tool_id == "tool_42"
        assert event.tool_result_text == "some file content"
        assert event.tool_is_error is False

    def test_tool_result_multipart_content(self) -> None:
        raw = make_user_tool_result(
            tool_use_id="tool_42",
            content=[
                {"type": "text", "text": "part one"},
                {"type": "text", "text": "part two"},
                {"type": "image", "data": "..."},
            ],
        )
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.tool_result_text == "part one\npart two"

    def test_tool_result_error(self) -> None:
        raw = make_user_tool_result(
            tool_use_id="tool_42",
            content="command failed",
            is_error=True,
        )
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.tool_is_error is True

    def test_user_with_string_content_returns_none(self) -> None:
        raw = {"type": "user", "message": {"content": "just a string"}}
        assert parse_line(json.dumps(raw)) is None

    def test_user_with_no_tool_result_blocks(self) -> None:
        raw = {"type": "user", "message": {"content": [{"type": "text", "text": "hi"}]}}
        assert parse_line(json.dumps(raw)) is None


# ---------------------------------------------------------------------------
# parse_line: result
# ---------------------------------------------------------------------------

class TestParseResult:
    def test_successful_result(self) -> None:
        raw = make_result(
            session_id="sess-final",
            cost_usd=0.0123,
            duration_ms=45000,
            num_turns=5,
            input_tokens=10000,
            output_tokens=3000,
        )
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.kind == EventKind.SESSION_RESULT
        assert event.session_id == "sess-final"
        assert event.cost_usd == pytest.approx(0.0123)
        assert event.duration_ms == 45000
        assert event.num_turns == 5
        assert event.input_tokens == 10000
        assert event.output_tokens == 3000
        assert event.is_error is False
        assert event.result_text == "Some output text"

    def test_error_result(self) -> None:
        raw = make_result(is_error=True)
        event = parse_line(json.dumps(raw))
        assert event is not None
        assert event.is_error is True


# ---------------------------------------------------------------------------
# unpack_assistant_content
# ---------------------------------------------------------------------------

class TestUnpackAssistantContent:
    def test_text_block(self) -> None:
        msg = {"content": [{"type": "text", "text": "Hello there"}]}
        events = unpack_assistant_content(msg)
        assert len(events) == 1
        assert events[0].kind == EventKind.PROSE
        assert events[0].text == "Hello there"
        assert events[0].block_index == 0

    def test_empty_text_block_skipped(self) -> None:
        msg = {"content": [{"type": "text", "text": ""}]}
        events = unpack_assistant_content(msg)
        assert len(events) == 0

    def test_thinking_block(self) -> None:
        msg = {"content": [{"type": "thinking", "thinking": "Let me consider..."}]}
        events = unpack_assistant_content(msg)
        assert len(events) == 1
        assert events[0].kind == EventKind.THINKING
        assert events[0].text == "Let me consider..."

    def test_empty_thinking_block_skipped(self) -> None:
        msg = {"content": [{"type": "thinking", "thinking": ""}]}
        assert len(unpack_assistant_content(msg)) == 0

    def test_tool_use_block(self) -> None:
        msg = {
            "content": [
                {
                    "type": "tool_use",
                    "name": "Bash",
                    "id": "tool_abc",
                    "input": {"command": "ls -la"},
                },
            ],
        }
        events = unpack_assistant_content(msg)
        # tool_use produces TOOL_START + TOOL_END pair
        assert len(events) == 2
        assert events[0].kind == EventKind.TOOL_START
        assert events[0].tool_kind == ToolKind.BASH
        assert events[0].tool_name == "Bash"
        assert events[0].tool_id == "tool_abc"
        assert events[1].kind == EventKind.TOOL_END
        assert events[1].tool_args == {"command": "ls -la"}

    def test_mixed_content(self) -> None:
        msg = {
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "I'll read a file"},
                {
                    "type": "tool_use",
                    "name": "Read",
                    "id": "t1",
                    "input": {"file_path": "/tmp/foo"},
                },
            ],
        }
        events = unpack_assistant_content(msg)
        kinds = [e.kind for e in events]
        assert kinds == [
            EventKind.THINKING,
            EventKind.PROSE,
            EventKind.TOOL_START,
            EventKind.TOOL_END,
        ]
        # Verify block indices match position
        assert events[0].block_index == 0
        assert events[1].block_index == 1
        assert events[2].block_index == 2
        assert events[3].block_index == 2

    def test_empty_content(self) -> None:
        assert unpack_assistant_content({"content": []}) == []

    def test_missing_content_key(self) -> None:
        assert unpack_assistant_content({}) == []

    def test_unknown_block_type_ignored(self) -> None:
        msg = {"content": [{"type": "image", "data": "..."}]}
        assert unpack_assistant_content(msg) == []
