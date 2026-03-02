"""Tests for the BlockAccumulator."""
from __future__ import annotations

from claude_ralph_harness.cli import (
    BlockAccumulator,
    EventKind,
    StreamEvent,
    ToolKind,
)


class TestBlockAccumulator:
    def test_passthrough_for_non_tool_events(self) -> None:
        acc = BlockAccumulator()
        prose = StreamEvent(kind=EventKind.PROSE, text="hello")
        assert acc.feed(prose) is prose

        turn_start = StreamEvent(kind=EventKind.TURN_START, model="x")
        assert acc.feed(turn_start) is turn_start

    def test_tool_start_passes_through(self) -> None:
        acc = BlockAccumulator()
        start = StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.READ,
            tool_id="t1",
            tool_name="Read",
            block_index=1,
        )
        result = acc.feed(start)
        assert result is start

    def test_input_chunks_absorbed(self) -> None:
        acc = BlockAccumulator()
        # Register the tool
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.BASH,
            tool_id="t1",
            tool_name="Bash",
            block_index=1,
        ))
        # Feed input chunks, all should be absorbed (return None)
        assert acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='{"comm',
            block_index=1,
        )) is None
        assert acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='and": "ls"}',
            block_index=1,
        )) is None

    def test_tool_end_assembles_json_args(self) -> None:
        acc = BlockAccumulator()
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.BASH,
            tool_id="t1",
            tool_name="Bash",
            block_index=1,
        ))
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='{"command":',
            block_index=1,
        ))
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk=' "ls -la"}',
            block_index=1,
        ))

        end = StreamEvent(kind=EventKind.TOOL_END, block_index=1)
        result = acc.feed(end)

        assert result is not None
        assert result.kind == EventKind.TOOL_END
        assert result.tool_kind == ToolKind.BASH
        assert result.tool_id == "t1"
        assert result.tool_name == "Bash"
        assert result.tool_args == {"command": "ls -la"}

    def test_tool_end_with_invalid_json_falls_back_to_raw(self) -> None:
        acc = BlockAccumulator()
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.READ,
            tool_id="t2",
            tool_name="Read",
            block_index=0,
        ))
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk="not valid json{{{",
            block_index=0,
        ))

        result = acc.feed(StreamEvent(kind=EventKind.TOOL_END, block_index=0))
        assert result is not None
        assert result.tool_args == {"_raw": "not valid json{{{"}

    def test_tool_end_with_no_chunks_gives_empty_args(self) -> None:
        acc = BlockAccumulator()
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.GLOB,
            tool_id="t3",
            tool_name="Glob",
            block_index=2,
        ))
        result = acc.feed(StreamEvent(kind=EventKind.TOOL_END, block_index=2))
        assert result is not None
        assert result.tool_args == {}

    def test_content_block_stop_for_non_tool_block_returns_none(self) -> None:
        """content_block_stop for a text or thinking block (no tool_start registered)."""
        acc = BlockAccumulator()
        result = acc.feed(StreamEvent(kind=EventKind.TOOL_END, block_index=0))
        assert result is None

    def test_multiple_concurrent_tools(self) -> None:
        """Two tools at different block indices should be tracked independently."""
        acc = BlockAccumulator()

        # Start tool at index 1
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.READ,
            tool_id="t_read",
            tool_name="Read",
            block_index=1,
        ))
        # Start tool at index 3
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_START,
            tool_kind=ToolKind.BASH,
            tool_id="t_bash",
            tool_name="Bash",
            block_index=3,
        ))

        # Interleaved chunks
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='{"file_path": "/tmp/a"}',
            block_index=1,
        ))
        acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='{"command": "pwd"}',
            block_index=3,
        ))

        # End tool at index 3 first
        result_bash = acc.feed(StreamEvent(kind=EventKind.TOOL_END, block_index=3))
        assert result_bash is not None
        assert result_bash.tool_name == "Bash"
        assert result_bash.tool_args == {"command": "pwd"}

        # End tool at index 1
        result_read = acc.feed(StreamEvent(kind=EventKind.TOOL_END, block_index=1))
        assert result_read is not None
        assert result_read.tool_name == "Read"
        assert result_read.tool_args == {"file_path": "/tmp/a"}

    def test_input_chunk_for_unknown_block_index_does_not_crash(self) -> None:
        acc = BlockAccumulator()
        # Input chunk with no preceding TOOL_START, should silently return None
        result = acc.feed(StreamEvent(
            kind=EventKind.TOOL_INPUT_CHUNK,
            tool_input_chunk='{"x":1}',
            block_index=99,
        ))
        assert result is None
