"""Tests for the render function and tool summary rendering."""
from __future__ import annotations

from claude_ralph_harness.cli import (
    Config,
    EventKind,
    RenderState,
    SessionStats,
    StreamEvent,
    ToolKind,
    _render_tool_summary,
    render,
)


def _render_event(
    event: StreamEvent,
    config: Config | None = None,
    rs: RenderState | None = None,
) -> str:
    """Helper: render a single event with default config/state."""
    if config is None:
        config = Config()
    if rs is None:
        rs = RenderState()
    stats = SessionStats()
    return render(event, config, stats, rs)


# ---------------------------------------------------------------------------
# render: INIT
# ---------------------------------------------------------------------------

class TestRenderInit:
    def test_init_shows_session_id(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.INIT, session_id="abcdef1234567890",
        ))
        assert "[session abcdef12]" in out

    def test_init_with_no_session_id(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.INIT))
        assert "[session ]" in out


# ---------------------------------------------------------------------------
# render: TURN_START
# ---------------------------------------------------------------------------

class TestRenderTurnStart:
    def test_shows_model_name(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_START, model="claude-sonnet-4-20250514",
        ))
        assert "claude-sonnet-4-20250514" in out

    def test_shows_input_tokens(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_START, model="x", input_tokens=5000,
        ))
        assert "5.0k in" in out

    def test_no_tokens_when_zero(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_START, model="x", input_tokens=0,
        ))
        assert "in)" not in out

    def test_resets_render_state(self) -> None:
        rs = RenderState(in_prose=True, prose_line_started=True, turn_had_output=True)
        _render_event(StreamEvent(kind=EventKind.TURN_START, model="x"), rs=rs)
        assert rs.in_prose is False
        assert rs.prose_line_started is False
        assert rs.turn_had_output is False


# ---------------------------------------------------------------------------
# render: PROSE
# ---------------------------------------------------------------------------

class TestRenderProse:
    def test_empty_text_returns_empty(self) -> None:
        assert _render_event(StreamEvent(kind=EventKind.PROSE, text="")) == ""
        assert _render_event(StreamEvent(kind=EventKind.PROSE, text=None)) == ""

    def test_simple_text_gets_prefix(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.PROSE, text="Hello"))
        # Should contain the robot prefix
        assert "\U0001f916 > " in out
        assert "Hello" in out

    def test_multiline_each_line_gets_prefix(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.PROSE, text="A\nB\n"))
        # "A\n" gets prefix for A, "B\n" gets prefix for B.
        # The trailing \n resets prose_line_started but no new char follows to trigger a third prefix.
        assert out.count("\U0001f916 > ") == 2

    def test_sets_render_state(self) -> None:
        rs = RenderState()
        _render_event(StreamEvent(kind=EventKind.PROSE, text="hi"), rs=rs)
        assert rs.in_prose is True
        assert rs.prose_line_started is True
        assert rs.turn_had_output is True

    def test_newline_resets_prose_line_started(self) -> None:
        rs = RenderState()
        _render_event(StreamEvent(kind=EventKind.PROSE, text="hi\n"), rs=rs)
        assert rs.prose_line_started is False

    def test_streaming_prose_across_multiple_events(self) -> None:
        rs = RenderState()
        out1 = _render_event(StreamEvent(kind=EventKind.PROSE, text="He"), rs=rs)
        out2 = _render_event(StreamEvent(kind=EventKind.PROSE, text="llo"), rs=rs)
        # First event gets prefix, second continues on same line
        assert "\U0001f916 > " in out1
        assert out2 == "llo"  # no prefix, just text


# ---------------------------------------------------------------------------
# render: THINKING
# ---------------------------------------------------------------------------

class TestRenderThinking:
    def test_thinking_without_show_thinking_shows_indicator_once(self) -> None:
        rs = RenderState()
        config = Config(show_thinking=False)
        out1 = _render_event(
            StreamEvent(kind=EventKind.THINKING, text="hmm"), config=config, rs=rs,
        )
        assert "thinking..." in out1
        assert rs.thinking_shown is True

        # Second thinking delta should be empty
        out2 = _render_event(
            StreamEvent(kind=EventKind.THINKING, text="more"), config=config, rs=rs,
        )
        assert out2 == ""

    def test_thinking_with_show_thinking_shows_content(self) -> None:
        config = Config(show_thinking=True)
        out = _render_event(
            StreamEvent(kind=EventKind.THINKING, text="deep thoughts"), config=config,
        )
        assert "deep thoughts" in out

    def test_thinking_sets_is_thinking(self) -> None:
        rs = RenderState()
        _render_event(StreamEvent(kind=EventKind.THINKING, text="x"), rs=rs)
        assert rs.is_thinking is True


# ---------------------------------------------------------------------------
# render: TOOL_START
# ---------------------------------------------------------------------------

class TestRenderToolStart:
    def test_shows_tool_name(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_START, tool_name="Read",
        ))
        assert "\U0001f527" in out
        assert "Read" in out

    def test_adds_newline_if_prose_was_in_progress(self) -> None:
        rs = RenderState(in_prose=True, prose_line_started=True)
        out = _render_event(
            StreamEvent(kind=EventKind.TOOL_START, tool_name="Bash"), rs=rs,
        )
        assert out.startswith("\n")
        assert rs.in_prose is False

    def test_no_extra_newline_if_not_in_prose(self) -> None:
        rs = RenderState(in_prose=False, prose_line_started=False)
        out = _render_event(
            StreamEvent(kind=EventKind.TOOL_START, tool_name="Bash"), rs=rs,
        )
        assert out.startswith("\n")  # the normal leading newline
        assert not out.startswith("\n\n")  # but not double

    def test_sets_turn_had_output(self) -> None:
        rs = RenderState()
        _render_event(StreamEvent(kind=EventKind.TOOL_START, tool_name="X"), rs=rs)
        assert rs.turn_had_output is True


# ---------------------------------------------------------------------------
# render: TOOL_END
# ---------------------------------------------------------------------------

class TestRenderToolEnd:
    def test_with_args_shows_summary(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.BASH,
            tool_args={"command": "echo hi"},
        ))
        assert "echo hi" in out

    def test_without_args_just_newline(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_END, tool_args=None,
        ))
        assert out == "\n"


# ---------------------------------------------------------------------------
# render: TOOL_RESULT
# ---------------------------------------------------------------------------

class TestRenderToolResult:
    def test_error_result(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_RESULT,
            tool_result_text="command not found",
            tool_is_error=True,
        ))
        assert "ERROR:" in out
        assert "command not found" in out

    def test_empty_result(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_RESULT, tool_result_text="   ",
        ))
        assert "(empty)" in out

    def test_normal_result_preview(self) -> None:
        text = "\n".join(f"line {i}" for i in range(20))
        out = _render_event(StreamEvent(
            kind=EventKind.TOOL_RESULT, tool_result_text=text,
        ))
        assert "line 0" in out
        assert "more lines" in out

    def test_show_tool_output_full(self) -> None:
        text = "\n".join(f"line {i}" for i in range(20))
        config = Config(show_tool_output=True)
        out = _render_event(
            StreamEvent(kind=EventKind.TOOL_RESULT, tool_result_text=text),
            config=config,
        )
        assert "line 19" in out
        assert "more lines" not in out


# ---------------------------------------------------------------------------
# render: TURN_END
# ---------------------------------------------------------------------------

class TestRenderTurnEnd:
    def test_end_turn_shows_separator(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_END, stop_reason="end_turn", output_tokens=1500,
        ))
        assert "---" in out
        assert "1.5k out" in out

    def test_tool_use_minimal_output(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_END, stop_reason="tool_use",
        ))
        # tool_use means more content follows, no separator
        assert "---" not in out

    def test_closes_dangling_prose(self) -> None:
        rs = RenderState(in_prose=True, prose_line_started=True)
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_END, stop_reason="end_turn",
        ), rs=rs)
        assert out.startswith("\n")  # close the dangling line
        assert rs.in_prose is False

    def test_unknown_stop_reason(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.TURN_END, stop_reason="max_tokens",
        ))
        assert "max_tokens" in out

    def test_no_stop_reason(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.TURN_END))
        assert out == ""  # empty string for no reason and no dangling prose


# ---------------------------------------------------------------------------
# render: SESSION_RESULT
# ---------------------------------------------------------------------------

class TestRenderSessionResult:
    def test_success(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.SESSION_RESULT,
            cost_usd=0.0042,
            duration_ms=12000,
            num_turns=3,
        ))
        assert "[DONE]" in out
        assert "$0.0042" in out
        assert "12.0s" in out
        assert "3 turns" in out

    def test_error(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.SESSION_RESULT, is_error=True,
        ))
        assert "[ERROR]" in out

    def test_no_cost_or_duration(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.SESSION_RESULT))
        assert "[DONE]" in out
        assert "$" not in out


# ---------------------------------------------------------------------------
# render: UNKNOWN
# ---------------------------------------------------------------------------

class TestRenderUnknown:
    def test_without_verbose_empty(self) -> None:
        out = _render_event(StreamEvent(
            kind=EventKind.UNKNOWN, raw={"type": "new_thing"},
        ))
        assert out == ""

    def test_with_verbose_shows_raw(self) -> None:
        config = Config(verbose=True)
        out = _render_event(
            StreamEvent(kind=EventKind.UNKNOWN, raw={"type": "new_thing"}),
            config=config,
        )
        assert "[?]" in out
        assert "new_thing" in out

    def test_verbose_but_no_raw(self) -> None:
        config = Config(verbose=True)
        out = _render_event(
            StreamEvent(kind=EventKind.UNKNOWN), config=config,
        )
        assert out == ""


# ---------------------------------------------------------------------------
# render: unhandled EventKind
# ---------------------------------------------------------------------------

class TestRenderFallthrough:
    def test_probe_event_returns_empty(self) -> None:
        out = _render_event(StreamEvent(kind=EventKind.PROBE))
        assert out == ""


# ---------------------------------------------------------------------------
# _render_tool_summary
# ---------------------------------------------------------------------------

class TestRenderToolSummary:
    def test_read_basic(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.READ,
            tool_args={"file_path": "/tmp/foo.py"},
        ))
        assert out == "/tmp/foo.py"

    def test_read_with_offset_and_limit(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.READ,
            tool_args={"file_path": "/f.py", "offset": 10, "limit": 20},
        ))
        assert "[10:30]" in out

    def test_write(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.WRITE,
            tool_args={"file_path": "/out.txt"},
        ))
        assert out == "/out.txt"

    def test_edit(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.EDIT,
            tool_args={"file_path": "/f.py", "old_string": "foo", "new_string": "bar"},
        ))
        assert "/f.py" in out
        assert '"foo"' in out
        assert '"bar"' in out

    def test_bash(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.BASH,
            tool_args={"command": "ls -la /tmp"},
        ))
        assert out == "ls -la /tmp"

    def test_glob(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.GLOB,
            tool_args={"pattern": "**/*.py", "path": "/src"},
        ))
        assert "**/*.py" in out
        assert "in /src" in out

    def test_glob_without_path(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.GLOB,
            tool_args={"pattern": "*.txt"},
        ))
        assert out == "*.txt"
        assert "in" not in out

    def test_grep(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.GREP,
            tool_args={"pattern": "TODO", "path": "/src"},
        ))
        assert "/TODO/" in out
        assert "in /src" in out

    def test_web_fetch(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.WEB_FETCH,
            tool_args={"url": "https://example.com/api"},
        ))
        assert "https://example.com/api" in out

    def test_web_search(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.WEB_SEARCH,
            tool_args={"query": "python async best practices"},
        ))
        assert "python async best practices" in out

    def test_agent(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.AGENT,
            tool_args={"description": "explore codebase"},
        ))
        assert "explore codebase" in out

    def test_agent_falls_back_to_prompt(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.AGENT,
            tool_args={"prompt": "find all tests"},
        ))
        assert "find all tests" in out

    def test_task_create(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_CREATE,
            tool_args={"subject": "Fix the login bug"},
        ))
        assert "Fix the login bug" in out

    def test_task_update_with_status(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_UPDATE,
            tool_args={"taskId": "42", "status": "completed"},
        ))
        assert "task 42" in out
        assert "-> completed" in out

    def test_task_update_without_status(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_UPDATE,
            tool_args={"taskId": "7"},
        ))
        assert out == "task 7"

    def test_ask_user(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.ASK_USER,
            tool_args={"questions": [{"question": "Which approach?"}]},
        ))
        assert "Which approach?" in out

    def test_ask_user_empty_questions(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.ASK_USER,
            tool_args={"questions": []},
        ))
        assert out == "?"

    def test_skill(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.SKILL,
            tool_args={"skill": "commit"},
        ))
        assert out == "commit"

    def test_other_tool(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.OTHER,
            tool_args={"some_key": "some_value"},
        ))
        assert "some_key" in out
        assert "some_value" in out

    def test_no_args(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.OTHER,
            tool_args=None,
        ))
        assert out == "{}"

    def test_long_command_truncated(self) -> None:
        long_cmd = "x" * 200
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.BASH,
            tool_args={"command": long_cmd},
        ))
        assert len(out) <= 120
        assert out.endswith("...")

    def test_task_list(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_LIST,
            tool_args={},
        ))
        assert out == "{}"

    def test_task_get(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_GET,
            tool_args={"taskId": "3"},
        ))
        # Falls through to OTHER/fallback
        assert "3" in out

    def test_task_output(self) -> None:
        out = _render_tool_summary(StreamEvent(
            kind=EventKind.TOOL_END,
            tool_kind=ToolKind.TASK_OUTPUT,
            tool_args={"task_id": "abc"},
        ))
        assert "abc" in out
