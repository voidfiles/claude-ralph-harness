"""Tests for helper/utility functions and ANSI styling."""
from __future__ import annotations

import pytest

from claude_ralph_harness.cli import (
    RESET,
    ToolKind,
    _first_line,
    _format_duration,
    _format_tokens,
    _preview_block,
    _tool_kind_from_name,
    _truncate,
    styled,
)


# ---------------------------------------------------------------------------
# _truncate
# ---------------------------------------------------------------------------

class TestTruncate:
    def test_short_string_unchanged(self) -> None:
        assert _truncate("hello", 10) == "hello"

    def test_exact_length_unchanged(self) -> None:
        assert _truncate("hello", 5) == "hello"

    def test_long_string_truncated_with_ellipsis(self) -> None:
        result = _truncate("hello world", 8)
        assert result == "hello..."
        assert len(result) == 8

    def test_default_max_len_is_120(self) -> None:
        short = "a" * 120
        assert _truncate(short) == short
        long = "a" * 121
        assert _truncate(long) == "a" * 117 + "..."

    def test_empty_string(self) -> None:
        assert _truncate("") == ""

    def test_unicode_truncation(self) -> None:
        # Characters, not bytes
        text = "\U0001f600" * 10
        result = _truncate(text, 6)
        assert result == "\U0001f600" * 3 + "..."


# ---------------------------------------------------------------------------
# _first_line
# ---------------------------------------------------------------------------

class TestFirstLine:
    def test_single_line(self) -> None:
        assert _first_line("hello world") == "hello world"

    def test_multiline_returns_first(self) -> None:
        assert _first_line("first\nsecond\nthird") == "first"

    def test_strips_whitespace(self) -> None:
        assert _first_line("  padded  \nmore") == "padded"

    def test_truncates_long_first_line(self) -> None:
        long_line = "x" * 200
        result = _first_line(long_line, 10)
        assert result == "xxxxxxx..."

    def test_empty_string(self) -> None:
        assert _first_line("") == ""


# ---------------------------------------------------------------------------
# _preview_block
# ---------------------------------------------------------------------------

class TestPreviewBlock:
    def test_short_block_unchanged(self) -> None:
        text = "line 1\nline 2\nline 3"
        assert _preview_block(text, max_lines=5) == text

    def test_exact_lines_unchanged(self) -> None:
        text = "\n".join(f"line {i}" for i in range(5))
        assert _preview_block(text, max_lines=5) == text

    def test_long_block_truncated(self) -> None:
        text = "\n".join(f"line {i}" for i in range(10))
        result = _preview_block(text, max_lines=3)
        assert "line 0" in result
        assert "line 1" in result
        assert "line 2" in result
        assert "7 more lines" in result
        # Should NOT contain line 3+
        assert "line 3\n" not in result.split("...")[0]

    def test_single_line_unchanged(self) -> None:
        assert _preview_block("just one") == "just one"


# ---------------------------------------------------------------------------
# _tool_kind_from_name
# ---------------------------------------------------------------------------

class TestToolKindFromName:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("Read", ToolKind.READ),
            ("Write", ToolKind.WRITE),
            ("Edit", ToolKind.EDIT),
            ("Bash", ToolKind.BASH),
            ("Glob", ToolKind.GLOB),
            ("Grep", ToolKind.GREP),
            ("WebFetch", ToolKind.WEB_FETCH),
            ("WebSearch", ToolKind.WEB_SEARCH),
            ("Agent", ToolKind.AGENT),
            ("TaskCreate", ToolKind.TASK_CREATE),
            ("TaskUpdate", ToolKind.TASK_UPDATE),
            ("TaskList", ToolKind.TASK_LIST),
            ("TaskGet", ToolKind.TASK_GET),
            ("TaskOutput", ToolKind.TASK_OUTPUT),
            ("AskUserQuestion", ToolKind.ASK_USER),
            ("Skill", ToolKind.SKILL),
        ],
    )
    def test_known_tools(self, name: str, expected: ToolKind) -> None:
        assert _tool_kind_from_name(name) == expected

    def test_unknown_tool_returns_other(self) -> None:
        assert _tool_kind_from_name("SomeFutureTool") == ToolKind.OTHER

    def test_empty_string(self) -> None:
        assert _tool_kind_from_name("") == ToolKind.OTHER

    def test_case_sensitive(self) -> None:
        assert _tool_kind_from_name("read") == ToolKind.OTHER
        assert _tool_kind_from_name("BASH") == ToolKind.OTHER


# ---------------------------------------------------------------------------
# _format_tokens
# ---------------------------------------------------------------------------

class TestFormatTokens:
    def test_small_number(self) -> None:
        assert _format_tokens(42) == "42"

    def test_zero(self) -> None:
        assert _format_tokens(0) == "0"

    def test_thousands(self) -> None:
        assert _format_tokens(1_000) == "1.0k"
        assert _format_tokens(1_500) == "1.5k"
        assert _format_tokens(999_999) == "1000.0k"

    def test_millions(self) -> None:
        assert _format_tokens(1_000_000) == "1.0M"
        assert _format_tokens(2_500_000) == "2.5M"

    def test_boundary_at_1000(self) -> None:
        assert _format_tokens(999) == "999"
        assert _format_tokens(1000) == "1.0k"


# ---------------------------------------------------------------------------
# _format_duration
# ---------------------------------------------------------------------------

class TestFormatDuration:
    def test_milliseconds(self) -> None:
        assert _format_duration(500) == "500ms"
        assert _format_duration(0) == "0ms"
        assert _format_duration(999) == "999ms"

    def test_seconds(self) -> None:
        assert _format_duration(1000) == "1.0s"
        assert _format_duration(5500) == "5.5s"
        assert _format_duration(59999) == "60.0s"

    def test_minutes(self) -> None:
        assert _format_duration(60000) == "1m0s"
        assert _format_duration(90000) == "1m30s"
        assert _format_duration(125000) == "2m5s"


# ---------------------------------------------------------------------------
# styled
# ---------------------------------------------------------------------------

class TestStyled:
    def test_no_color_mode_returns_plain(self) -> None:
        # _no_color is set True by conftest autouse fixture
        assert styled("hello", "1") == "hello"

    def test_no_codes_returns_plain(self) -> None:
        assert styled("hello") == "hello"

    def test_with_color_enabled(self, _disable_ansi: None) -> None:
        import claude_ralph_harness.cli as cli
        cli._no_color = False
        result = styled("hello", "1", "31")
        assert result == f"\033[1;31mhello{RESET}"

    def test_single_code(self, _disable_ansi: None) -> None:
        import claude_ralph_harness.cli as cli
        cli._no_color = False
        result = styled("test", "2")
        assert result == f"\033[2mtest{RESET}"
