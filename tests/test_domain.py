"""Tests for the loop domain model: CompletionPromise, TextAccumulator, LoopSummary."""
from __future__ import annotations

import pytest

from claude_ralph_harness.cli import (
    CompletionPromise,
    EventKind,
    IterationResult,
    LoopSummary,
    SessionStats,
    StreamEvent,
    TextAccumulator,
)


# ---------------------------------------------------------------------------
# CompletionPromise
# ---------------------------------------------------------------------------

class TestCompletionPromise:
    def test_tag_format(self) -> None:
        p = CompletionPromise("SKILL COMPLETE")
        assert p.tag == "<promise>SKILL COMPLETE</promise>"

    def test_fulfilled_when_tag_present(self) -> None:
        p = CompletionPromise("DONE")
        text = "Here is the result. <promise>DONE</promise> That's all."
        assert p.fulfilled_by(text) is True

    def test_not_fulfilled_without_tag(self) -> None:
        p = CompletionPromise("DONE")
        assert p.fulfilled_by("Here is the result. DONE. That's all.") is False

    def test_not_fulfilled_with_wrong_phrase(self) -> None:
        p = CompletionPromise("DONE")
        assert p.fulfilled_by("<promise>NOT DONE</promise>") is False

    def test_not_fulfilled_with_partial_tag(self) -> None:
        p = CompletionPromise("DONE")
        assert p.fulfilled_by("<promise>DONE") is False
        assert p.fulfilled_by("DONE</promise>") is False

    def test_fulfilled_at_start_of_text(self) -> None:
        p = CompletionPromise("X")
        assert p.fulfilled_by("<promise>X</promise>") is True

    def test_empty_text(self) -> None:
        p = CompletionPromise("X")
        assert p.fulfilled_by("") is False

    def test_custom_phrase_with_special_chars(self) -> None:
        p = CompletionPromise("ALL TESTS PASS (100%)")
        assert p.fulfilled_by("<promise>ALL TESTS PASS (100%)</promise>") is True


# ---------------------------------------------------------------------------
# TextAccumulator
# ---------------------------------------------------------------------------

class TestTextAccumulator:
    def test_collects_prose_events(self) -> None:
        ta = TextAccumulator()
        ta.feed(StreamEvent(kind=EventKind.PROSE, text="Hello "))
        ta.feed(StreamEvent(kind=EventKind.PROSE, text="world"))
        assert ta.full_text() == "Hello world"

    def test_ignores_non_prose_events(self) -> None:
        ta = TextAccumulator()
        ta.feed(StreamEvent(kind=EventKind.THINKING, text="hmm"))
        ta.feed(StreamEvent(kind=EventKind.TOOL_START, tool_name="Bash"))
        ta.feed(StreamEvent(kind=EventKind.PROSE, text="only this"))
        assert ta.full_text() == "only this"

    def test_ignores_prose_with_none_text(self) -> None:
        ta = TextAccumulator()
        ta.feed(StreamEvent(kind=EventKind.PROSE, text=None))
        assert ta.full_text() == ""

    def test_ignores_prose_with_empty_text(self) -> None:
        ta = TextAccumulator()
        ta.feed(StreamEvent(kind=EventKind.PROSE, text=""))
        assert ta.full_text() == ""

    def test_reset_clears(self) -> None:
        ta = TextAccumulator()
        ta.feed(StreamEvent(kind=EventKind.PROSE, text="stuff"))
        ta.reset()
        assert ta.full_text() == ""

    def test_empty_accumulator(self) -> None:
        ta = TextAccumulator()
        assert ta.full_text() == ""


# ---------------------------------------------------------------------------
# LoopSummary
# ---------------------------------------------------------------------------

def _make_iteration_result(
    iteration: int = 1,
    fulfilled: bool = False,
    cost: float = 0.01,
    duration: int = 5000,
) -> IterationResult:
    return IterationResult(
        iteration=iteration,
        text="some text",
        stats=SessionStats(),
        promise_fulfilled=fulfilled,
        cost_usd=cost,
        duration_ms=duration,
    )


class TestLoopSummary:
    def test_initial_state(self) -> None:
        ls = LoopSummary()
        assert ls.iterations_completed == 0
        assert ls.total_cost_usd == 0.0
        assert ls.total_duration_ms == 0
        assert ls.promise_fulfilled is False
        assert ls.results == []

    def test_record_single_iteration(self) -> None:
        ls = LoopSummary()
        ls.record(_make_iteration_result(iteration=1, cost=0.005, duration=3000))
        assert ls.iterations_completed == 1
        assert ls.total_cost_usd == 0.005
        assert ls.total_duration_ms == 3000
        assert ls.promise_fulfilled is False

    def test_record_multiple_iterations(self) -> None:
        ls = LoopSummary()
        ls.record(_make_iteration_result(iteration=1, cost=0.01, duration=5000))
        ls.record(_make_iteration_result(iteration=2, cost=0.02, duration=8000))
        ls.record(_make_iteration_result(iteration=3, cost=0.005, duration=2000, fulfilled=True))

        assert ls.iterations_completed == 3
        assert ls.total_cost_usd == pytest.approx(0.035)
        assert ls.total_duration_ms == 15000
        assert ls.promise_fulfilled is True

    def test_promise_fulfilled_stays_true(self) -> None:
        """Once any iteration fulfills the promise, the flag stays True."""
        ls = LoopSummary()
        ls.record(_make_iteration_result(fulfilled=True))
        ls.record(_make_iteration_result(fulfilled=False))
        assert ls.promise_fulfilled is True

    def test_summary_fulfilled(self) -> None:
        ls = LoopSummary()
        ls.record(_make_iteration_result(fulfilled=True, cost=0.042, duration=60000))
        summary = ls.summary()
        assert "Loop Summary" in summary
        assert "Iterations: 1" in summary
        assert "$0.0420" in summary
        assert "1m0s" in summary
        assert "COMPLETE" in summary

    def test_summary_max_iterations(self) -> None:
        ls = LoopSummary()
        ls.record(_make_iteration_result(fulfilled=False))
        summary = ls.summary()
        assert "MAX ITERATIONS REACHED" in summary
