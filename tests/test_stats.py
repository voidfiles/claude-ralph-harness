"""Tests for SessionStats tracking and summary output."""
from __future__ import annotations

import time

from claude_ralph_harness.cli import EventKind, SessionStats, StreamEvent


class TestSessionStats:
    def test_initial_state(self) -> None:
        stats = SessionStats()
        assert stats.tools_used == []
        assert stats.total_input_tokens == 0
        assert stats.total_output_tokens == 0
        assert stats.total_cache_read == 0
        assert stats.total_cache_write == 0
        assert stats.model is None
        assert stats.num_turns == 0

    def test_record_turn_start(self) -> None:
        stats = SessionStats()
        event = StreamEvent(
            kind=EventKind.TURN_START,
            model="claude-opus-4-20250514",
            input_tokens=5000,
            cache_read_tokens=300,
            cache_write_tokens=100,
        )
        stats.record_turn_start(event)

        assert stats.model == "claude-opus-4-20250514"
        assert stats.total_input_tokens == 5000
        assert stats.total_cache_read == 300
        assert stats.total_cache_write == 100
        assert stats.num_turns == 1

    def test_multiple_turns_accumulate(self) -> None:
        stats = SessionStats()
        for i in range(3):
            stats.record_turn_start(StreamEvent(
                kind=EventKind.TURN_START,
                model="sonnet",
                input_tokens=1000,
                cache_read_tokens=50,
                cache_write_tokens=10,
            ))
        assert stats.total_input_tokens == 3000
        assert stats.total_cache_read == 150
        assert stats.total_cache_write == 30
        assert stats.num_turns == 3

    def test_record_turn_end(self) -> None:
        stats = SessionStats()
        stats.record_turn_end(StreamEvent(kind=EventKind.TURN_END, output_tokens=800))
        assert stats.total_output_tokens == 800

    def test_record_tool(self) -> None:
        stats = SessionStats()
        stats.record_tool("Read")
        stats.record_tool("Read")
        stats.record_tool("Bash")
        assert stats.tools_used == ["Read", "Read", "Bash"]

    def test_record_result_overwrites_authoritative_totals(self) -> None:
        stats = SessionStats()
        # Simulate some streaming accumulation
        stats.total_input_tokens = 999
        stats.total_output_tokens = 111

        result_event = StreamEvent(
            kind=EventKind.SESSION_RESULT,
            input_tokens=5000,
            output_tokens=2000,
            cache_read_tokens=400,
            cache_write_tokens=100,
            num_turns=7,
        )
        stats.record_result(result_event)

        # Result's authoritative totals should overwrite
        assert stats.total_input_tokens == 5000
        assert stats.total_output_tokens == 2000
        assert stats.total_cache_read == 400
        assert stats.total_cache_write == 100
        assert stats.num_turns == 7

    def test_record_result_keeps_existing_if_zero(self) -> None:
        """If the result event has 0 for a field, don't overwrite accumulated value."""
        stats = SessionStats()
        stats.total_input_tokens = 999
        stats.total_output_tokens = 111

        result_event = StreamEvent(
            kind=EventKind.SESSION_RESULT,
            input_tokens=0,
            output_tokens=0,
        )
        stats.record_result(result_event)
        assert stats.total_input_tokens == 999
        assert stats.total_output_tokens == 111

    def test_update_dispatches_correctly(self) -> None:
        stats = SessionStats()
        stats.update(StreamEvent(
            kind=EventKind.TURN_START, model="opus", input_tokens=100,
        ))
        assert stats.num_turns == 1

        stats.update(StreamEvent(kind=EventKind.TURN_END, output_tokens=50))
        assert stats.total_output_tokens == 50

        stats.update(StreamEvent(
            kind=EventKind.TOOL_END, tool_name="Bash",
        ))
        assert stats.tools_used == ["Bash"]

        stats.update(StreamEvent(
            kind=EventKind.SESSION_RESULT, num_turns=1, input_tokens=100,
        ))
        assert stats.num_turns == 1

    def test_update_ignores_tool_end_without_name(self) -> None:
        stats = SessionStats()
        stats.update(StreamEvent(kind=EventKind.TOOL_END, tool_name=None))
        assert stats.tools_used == []

    def test_summary_contains_key_info(self) -> None:
        stats = SessionStats(start_time=time.time())
        stats.model = "claude-sonnet-4-20250514"
        stats.num_turns = 3
        stats.total_input_tokens = 5000
        stats.total_output_tokens = 2000
        stats.total_cache_read = 500
        stats.total_cache_write = 100
        stats.tools_used = ["Read", "Read", "Bash"]

        summary = stats.summary()
        assert "Session Summary" in summary
        assert "claude-sonnet-4-20250514" in summary
        assert "Turns: 3" in summary
        assert "5.0k in" in summary
        assert "2.0k out" in summary
        assert "500 cache-read" in summary
        assert "100 cache-write" in summary
        assert "Read(2)" in summary
        assert "Bash(1)" in summary

    def test_summary_without_model(self) -> None:
        stats = SessionStats(start_time=time.time())
        summary = stats.summary()
        assert "Model:" not in summary

    def test_summary_without_tools(self) -> None:
        stats = SessionStats(start_time=time.time())
        summary = stats.summary()
        assert "Tools:" not in summary

    def test_summary_without_cache(self) -> None:
        stats = SessionStats(start_time=time.time())
        stats.total_input_tokens = 100
        summary = stats.summary()
        assert "cache-read" not in summary
        assert "cache-write" not in summary
