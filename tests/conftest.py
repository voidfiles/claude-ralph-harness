"""Shared fixtures for the test suite."""
from __future__ import annotations

import json

import pytest

import claude_ralph_harness.cli as cli


@pytest.fixture(autouse=True)
def _disable_ansi() -> None:
    """Force no-color mode so assertions don't have to deal with escape codes."""
    original = cli._no_color
    cli._no_color = True
    yield
    cli._no_color = original


def jsonl(obj: dict) -> str:
    """Serialize a dict to a JSONL line (with trailing newline)."""
    return json.dumps(obj, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# Reusable raw JSON fixtures that mimic Claude Code's stream-json protocol
# ---------------------------------------------------------------------------

def make_system_event(session_id: str = "sess-abc123") -> dict:
    return {"type": "system", "session_id": session_id}


def make_message_start(
    model: str = "claude-sonnet-4-20250514",
    input_tokens: int = 1500,
    cache_read: int = 200,
    cache_write: int = 100,
) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "message_start",
            "message": {
                "model": model,
                "usage": {
                    "input_tokens": input_tokens,
                    "cache_read_input_tokens": cache_read,
                    "cache_creation_input_tokens": cache_write,
                },
            },
        },
    }


def make_text_block_start(index: int = 0) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text"},
        },
    }


def make_thinking_block_start(index: int = 0) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "thinking"},
        },
    }


def make_tool_use_block_start(
    name: str = "Read", tool_id: str = "tool_01", index: int = 1,
) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "tool_use", "name": name, "id": tool_id},
        },
    }


def make_text_delta(text: str, index: int = 0) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": text},
        },
    }


def make_thinking_delta(text: str, index: int = 0) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "thinking_delta", "thinking": text},
        },
    }


def make_input_json_delta(partial_json: str, index: int = 1) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "input_json_delta", "partial_json": partial_json},
        },
    }


def make_content_block_stop(index: int = 0) -> dict:
    return {
        "type": "stream_event",
        "event": {"type": "content_block_stop", "index": index},
    }


def make_message_delta(
    stop_reason: str = "end_turn", output_tokens: int = 500,
) -> dict:
    return {
        "type": "stream_event",
        "event": {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": output_tokens},
        },
    }


def make_result(
    session_id: str = "sess-abc123",
    cost_usd: float = 0.0042,
    duration_ms: int = 12000,
    num_turns: int = 3,
    input_tokens: int = 5000,
    output_tokens: int = 2000,
    is_error: bool = False,
) -> dict:
    d: dict = {
        "type": "result",
        "session_id": session_id,
        "cost_usd": cost_usd,
        "duration_ms": duration_ms,
        "num_turns": num_turns,
        "result": "Some output text",
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    }
    if is_error:
        d["subtype"] = "error"
    return d


def make_assistant_message(
    model: str = "claude-sonnet-4-20250514",
    content: list[dict] | None = None,
    stop_reason: str = "end_turn",
) -> dict:
    """Outer-layer assistant message (batch/non-streaming mode)."""
    if content is None:
        content = [{"type": "text", "text": "Hello world"}]
    return {
        "type": "assistant",
        "message": {
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "usage": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 50,
                "cache_creation_input_tokens": 0,
            },
        },
    }


def make_user_tool_result(
    tool_use_id: str = "tool_01",
    content: str | list[dict] = "file contents here",
    is_error: bool = False,
) -> dict:
    return {
        "type": "user",
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": content,
                    "is_error": is_error,
                },
            ],
        },
    }
