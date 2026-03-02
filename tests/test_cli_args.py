"""Tests for CLI argument parsing and main dispatch."""
from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from claude_ralph_harness.cli import main, parse_args, run_loop, LoopConfig


# ---------------------------------------------------------------------------
# parse_args
# ---------------------------------------------------------------------------

class TestParseArgs:
    def test_render_defaults(self) -> None:
        with patch("sys.argv", ["prog", "render"]):
            args = parse_args()
        assert args.command == "render"
        assert args.show_thinking is False
        assert args.no_color is False
        assert args.verbose is False
        assert args.show_tool_output is False

    def test_render_all_flags(self) -> None:
        with patch("sys.argv", [
            "prog", "render",
            "--show-thinking", "--no-color", "--verbose", "--show-tool-output",
        ]):
            args = parse_args()
        assert args.show_thinking is True
        assert args.no_color is True
        assert args.verbose is True
        assert args.show_tool_output is True

    def test_loop_required_prompt(self) -> None:
        with patch("sys.argv", ["prog", "loop", "--prompt", "PROMPT.md"]):
            args = parse_args()
        assert args.command == "loop"
        assert args.prompt == "PROMPT.md"
        assert args.completion_phrase == "SKILL COMPLETE"
        assert args.max_iterations == 50
        assert args.working_dir == "."

    def test_loop_all_options(self) -> None:
        with patch("sys.argv", [
            "prog", "loop",
            "--prompt", "my_prompt.md",
            "--completion-phrase", "ALL DONE",
            "--max-iterations", "10",
            "--working-dir", "/tmp/work",
            "--show-thinking",
            "--verbose",
        ]):
            args = parse_args()
        assert args.prompt == "my_prompt.md"
        assert args.completion_phrase == "ALL DONE"
        assert args.max_iterations == 10
        assert args.working_dir == "/tmp/work"
        assert args.show_thinking is True
        assert args.verbose is True

    def test_loop_missing_prompt_exits(self) -> None:
        with patch("sys.argv", ["prog", "loop"]):
            with pytest.raises(SystemExit):
                parse_args()

    def test_no_subcommand(self) -> None:
        with patch("sys.argv", ["prog"]):
            args = parse_args()
        assert args.command is None


# ---------------------------------------------------------------------------
# main dispatch
# ---------------------------------------------------------------------------

class TestMainDispatch:
    def test_no_subcommand_tty_exits_with_usage(self, capsys: pytest.CaptureFixture[str]) -> None:
        with (
            patch("sys.argv", ["prog"]),
            patch("sys.stdin") as mock_stdin,
            pytest.raises(SystemExit) as exc_info,
        ):
            mock_stdin.isatty.return_value = True
            main()

        assert exc_info.value.code == 1
        captured = capsys.readouterr()
        assert "claude-ralph-harness" in captured.out

    def test_no_subcommand_pipe_runs_render(self, capsys: pytest.CaptureFixture[str]) -> None:
        """When stdin is piped with no subcommand, should default to render mode."""
        with (
            patch("sys.argv", ["prog"]),
            patch("sys.stdin") as mock_stdin,
        ):
            mock_stdin.isatty.return_value = False
            mock_stdin.readline.return_value = ""  # immediate EOF
            main()

        captured = capsys.readouterr()
        assert "Session Summary" in captured.out


# ---------------------------------------------------------------------------
# run_loop: prompt file validation
# ---------------------------------------------------------------------------

class TestRunLoopValidation:
    def test_missing_prompt_file(self, capsys: pytest.CaptureFixture[str]) -> None:
        config = LoopConfig(prompt_file="/nonexistent/prompt.md")
        exit_code = run_loop(config)
        assert exit_code == 1

        captured = capsys.readouterr()
        assert "not found" in captured.err
