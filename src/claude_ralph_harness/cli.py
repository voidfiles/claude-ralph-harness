#!/usr/bin/env python3
"""
Ralph Loop Harness + Claude Code stream-json renderer.

Two modes:

  claude-ralph-harness render  - Reads JSONL from stdin and renders a human-friendly terminal view
  claude-ralph-harness loop    - Drives Claude iteratively until a completion promise is detected

Backward compat: piped stdin with no subcommand defaults to render mode.

Usage:
    claude -p --output-format stream-json --verbose "prompt" | claude-ralph-harness
    claude-ralph-harness loop --prompt PROMPT.md --max-iterations 50
    cat session.jsonl | claude-ralph-harness render --show-thinking --verbose

Stdlib only, no external deps.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty, Queue


# ---------------------------------------------------------------------------
# Ubiquitous Language: Domain enums
# ---------------------------------------------------------------------------

class EventKind(Enum):
    INIT = "init"
    TURN_START = "turn_start"
    PROSE = "prose"
    THINKING = "thinking"
    TOOL_START = "tool_start"
    TOOL_INPUT_CHUNK = "tool_input"
    TOOL_END = "tool_end"
    TOOL_RESULT = "tool_result"
    PROBE = "probe"
    TURN_END = "turn_end"
    SESSION_RESULT = "session_result"
    UNKNOWN = "unknown"


class ToolKind(Enum):
    READ = "Read"
    WRITE = "Write"
    EDIT = "Edit"
    BASH = "Bash"
    GLOB = "Glob"
    GREP = "Grep"
    WEB_FETCH = "WebFetch"
    WEB_SEARCH = "WebSearch"
    AGENT = "Agent"
    TASK_CREATE = "TaskCreate"
    TASK_UPDATE = "TaskUpdate"
    TASK_LIST = "TaskList"
    TASK_GET = "TaskGet"
    TASK_OUTPUT = "TaskOutput"
    ASK_USER = "AskUserQuestion"
    SKILL = "Skill"
    OTHER = "other"


class ProbeKind(Enum):
    AGENT_RUNNING = "agent_progress"
    SKILL_RUNNING = "skill_progress"
    BASH_RUNNING = "bash_progress"
    HOOK_RUNNING = "hook_progress"
    SEARCH_QUERY = "query_update"
    SEARCH_RESULTS = "search_results_received"
    WAITING = "waiting_for_task"
    OTHER = "other"


# ---------------------------------------------------------------------------
# Domain event (typed, frozen)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StreamEvent:
    kind: EventKind
    text: str | None = None
    tool_kind: ToolKind | None = None
    tool_id: str | None = None
    tool_name: str | None = None
    tool_input_chunk: str | None = None
    tool_args: dict | None = None
    tool_result_text: str | None = None
    tool_is_error: bool = False
    probe_kind: ProbeKind | None = None
    probe_data: dict | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    num_turns: int = 0
    is_error: bool = False
    stop_reason: str | None = None
    block_index: int = 0
    session_id: str | None = None
    result_text: str | None = None
    raw: dict | None = None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class Config:
    show_thinking: bool = False
    no_color: bool = False
    verbose: bool = False
    show_tool_output: bool = False


# ---------------------------------------------------------------------------
# ANSI styling
# ---------------------------------------------------------------------------

DIM = "2"
BOLD = "1"
ITALIC = "3"
RED = "31"
GREEN = "32"
YELLOW = "33"
BLUE = "34"
MAGENTA = "35"
CYAN = "36"
GRAY = "90"
RESET = "\033[0m"

_no_color = False


def styled(text: str, *codes: str) -> str:
    if _no_color or not codes:
        return text
    code_str = ";".join(codes)
    return f"\033[{code_str}m{text}{RESET}"


TOOL_ICON = "\U0001f527"  # 🔧
PROSE_PREFIX = "\U0001f916 > "  # 🤖 >
THINKING_ICON = "\U0001f4ad"  # 💭


@dataclass
class RenderState:
    """Mutable state for the renderer across events within a turn."""
    in_prose: bool = False          # currently inside a prose content block
    prose_line_started: bool = False  # have we printed the 🤖 > prefix for current prose line
    turn_had_output: bool = False   # did this turn produce any visible content (prose or tool)
    is_thinking: bool = False       # currently in a thinking block
    thinking_shown: bool = False    # have we shown the thinking indicator for this turn

    def reset_turn(self) -> None:
        self.in_prose = False
        self.prose_line_started = False
        self.turn_had_output = False
        self.is_thinking = False
        self.thinking_shown = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _truncate(text: str, max_len: int = 120) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len - 3] + "..."


def _first_line(text: str, max_len: int = 120) -> str:
    line = text.split("\n", 1)[0].strip()
    return _truncate(line, max_len)


def _preview_block(text: str, max_lines: int = 5) -> str:
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    shown = "\n".join(lines[:max_lines])
    remaining = len(lines) - max_lines
    return f"{shown}\n{styled(f'  ... ({remaining} more lines)', GRAY)}"


def _tool_kind_from_name(name: str) -> ToolKind:
    for tk in ToolKind:
        if tk.value == name:
            return tk
    return ToolKind.OTHER


def _format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _format_duration(ms: int) -> str:
    if ms < 1000:
        return f"{ms}ms"
    secs = ms / 1000
    if secs < 60:
        return f"{secs:.1f}s"
    mins = int(secs // 60)
    remaining = secs % 60
    return f"{mins}m{remaining:.0f}s"


# ---------------------------------------------------------------------------
# Contour 1: Protocol Translation (Anti-Corruption Layer)
# ---------------------------------------------------------------------------

def parse_line(raw_json: str, verbose: bool = False) -> StreamEvent | None:
    """Translate one raw JSONL line into a typed StreamEvent.
    Returns None for unparseable or ignorable lines."""
    if not raw_json:
        return None

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        print(f"[parse error] {e}", file=sys.stderr)
        return None

    if not isinstance(data, dict):
        return None

    msg_type = data.get("type", "")

    # --- system/init ---
    if msg_type == "system":
        return StreamEvent(
            kind=EventKind.INIT,
            session_id=data.get("session_id"),
            raw=data if verbose else None,
        )

    # --- stream_event (inner layer, with --include-partial-messages) ---
    if msg_type == "stream_event":
        return _parse_stream_event(data, verbose)

    # --- assistant (complete message, outer layer) ---
    if msg_type == "assistant":
        return _parse_assistant(data, verbose)

    # --- user (tool results) ---
    if msg_type == "user":
        return _parse_user(data, verbose)

    # --- result (final) ---
    if msg_type == "result":
        return _parse_result(data)

    # Anything else
    if verbose:
        return StreamEvent(kind=EventKind.UNKNOWN, raw=data)
    return None


def _parse_stream_event(data: dict, verbose: bool) -> StreamEvent | None:
    event = data.get("event", {})
    event_type = event.get("type", "")

    if event_type == "message_start":
        msg = event.get("message", {})
        usage = msg.get("usage", {})
        return StreamEvent(
            kind=EventKind.TURN_START,
            model=msg.get("model"),
            input_tokens=usage.get("input_tokens", 0),
            cache_read_tokens=usage.get("cache_read_input_tokens", 0),
            cache_write_tokens=usage.get("cache_creation_input_tokens", 0),
        )

    if event_type == "content_block_start":
        block = event.get("content_block", {})
        block_type = block.get("type", "")
        idx = event.get("index", 0)

        if block_type == "text":
            return StreamEvent(kind=EventKind.PROSE, text="", block_index=idx)

        if block_type == "thinking":
            return StreamEvent(kind=EventKind.THINKING, text="", block_index=idx)

        if block_type == "tool_use":
            name = block.get("name", "unknown")
            return StreamEvent(
                kind=EventKind.TOOL_START,
                tool_kind=_tool_kind_from_name(name),
                tool_id=block.get("id"),
                tool_name=name,
                block_index=idx,
            )

        return None

    if event_type == "content_block_delta":
        delta = event.get("delta", {})
        delta_type = delta.get("type", "")
        idx = event.get("index", 0)

        if delta_type == "text_delta":
            return StreamEvent(
                kind=EventKind.PROSE,
                text=delta.get("text", ""),
                block_index=idx,
            )

        if delta_type == "thinking_delta":
            return StreamEvent(
                kind=EventKind.THINKING,
                text=delta.get("thinking", ""),
                block_index=idx,
            )

        if delta_type == "input_json_delta":
            return StreamEvent(
                kind=EventKind.TOOL_INPUT_CHUNK,
                tool_input_chunk=delta.get("partial_json", ""),
                block_index=idx,
            )

        # signature_delta: ignore
        return None

    if event_type == "content_block_stop":
        idx = event.get("index", 0)
        return StreamEvent(kind=EventKind.TOOL_END, block_index=idx)

    if event_type == "message_delta":
        delta = event.get("delta", {})
        usage = event.get("usage", {})
        return StreamEvent(
            kind=EventKind.TURN_END,
            stop_reason=delta.get("stop_reason"),
            output_tokens=usage.get("output_tokens", 0),
        )

    if event_type in ("message_stop", "ping"):
        return None

    if verbose:
        return StreamEvent(kind=EventKind.UNKNOWN, raw=data)
    return None


def _parse_assistant(data: dict, verbose: bool) -> StreamEvent | None:
    """Parse a complete assistant message (outer layer, no --include-partial-messages).
    Returns TURN_START with the full message stashed in raw so the main loop
    can unpack content blocks."""
    msg = data.get("message", {})
    if not msg:
        return None

    usage = msg.get("usage", {})
    # Always stash the message in raw so batch mode can unpack content blocks
    return StreamEvent(
        kind=EventKind.TURN_START,
        model=msg.get("model"),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=usage.get("cache_read_input_tokens", 0),
        cache_write_tokens=usage.get("cache_creation_input_tokens", 0),
        stop_reason=msg.get("stop_reason"),
        raw=msg,
    )


def _parse_user(data: dict, verbose: bool) -> StreamEvent | None:
    """Parse a user message (tool results)."""
    msg = data.get("message", {})
    content = msg.get("content", [])
    if isinstance(content, str):
        return None

    # Emit tool results
    for block in content:
        if isinstance(block, dict) and block.get("type") == "tool_result":
            result_content = block.get("content", "")
            if isinstance(result_content, list):
                # Multi-part result, extract text parts
                parts = []
                for part in result_content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
                result_content = "\n".join(parts)
            return StreamEvent(
                kind=EventKind.TOOL_RESULT,
                tool_id=block.get("tool_use_id"),
                tool_result_text=str(result_content),
                tool_is_error=block.get("is_error", False),
            )

    return None


def _parse_result(data: dict) -> StreamEvent:
    usage = data.get("usage", {})
    return StreamEvent(
        kind=EventKind.SESSION_RESULT,
        session_id=data.get("session_id"),
        result_text=data.get("result"),
        is_error=data.get("subtype") == "error",
        cost_usd=data.get("cost_usd", 0.0),
        duration_ms=data.get("duration_ms", 0),
        num_turns=data.get("num_turns", 0),
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        cache_read_tokens=usage.get("cache_read_input_tokens", 0),
        cache_write_tokens=usage.get("cache_creation_input_tokens", 0),
    )


def unpack_assistant_content(msg: dict) -> list[StreamEvent]:
    """For outer-layer assistant messages, unpack content blocks into events."""
    events: list[StreamEvent] = []
    content = msg.get("content", [])

    for i, block in enumerate(content):
        btype = block.get("type", "")

        if btype == "text":
            text = block.get("text", "")
            if text:
                events.append(StreamEvent(kind=EventKind.PROSE, text=text, block_index=i))

        elif btype == "thinking":
            text = block.get("thinking", "")
            if text:
                events.append(StreamEvent(kind=EventKind.THINKING, text=text, block_index=i))

        elif btype == "tool_use":
            name = block.get("name", "unknown")
            tk = _tool_kind_from_name(name)
            events.append(StreamEvent(
                kind=EventKind.TOOL_START,
                tool_kind=tk,
                tool_id=block.get("id"),
                tool_name=name,
                block_index=i,
            ))
            events.append(StreamEvent(
                kind=EventKind.TOOL_END,
                tool_kind=tk,
                tool_id=block.get("id"),
                tool_name=name,
                tool_args=block.get("input", {}),
                block_index=i,
            ))

    return events


# ---------------------------------------------------------------------------
# Contour 2: Block Accumulator
# ---------------------------------------------------------------------------

class BlockAccumulator:
    """Tracks in-flight tool invocations, accumulating input_json_delta chunks
    until content_block_stop fires, then emits TOOL_END with parsed args."""

    def __init__(self) -> None:
        # block_index -> {"name": str, "tool_kind": ToolKind, "tool_id": str, "json_chunks": [str]}
        self._blocks: dict[int, dict] = {}

    def feed(self, event: StreamEvent) -> StreamEvent | None:
        """Returns the event to process, or None if absorbed."""
        if event.kind == EventKind.TOOL_START:
            self._blocks[event.block_index] = {
                "name": event.tool_name,
                "tool_kind": event.tool_kind,
                "tool_id": event.tool_id,
                "json_chunks": [],
            }
            return event

        if event.kind == EventKind.TOOL_INPUT_CHUNK:
            block = self._blocks.get(event.block_index)
            if block:
                block["json_chunks"].append(event.tool_input_chunk or "")
            return None  # absorbed

        if event.kind == EventKind.TOOL_END:
            block = self._blocks.pop(event.block_index, None)
            if block and block["json_chunks"]:
                raw_json = "".join(block["json_chunks"])
                try:
                    args = json.loads(raw_json)
                except json.JSONDecodeError:
                    args = {"_raw": raw_json}
                return StreamEvent(
                    kind=EventKind.TOOL_END,
                    tool_kind=block["tool_kind"],
                    tool_id=block["tool_id"],
                    tool_name=block["name"],
                    tool_args=args,
                    block_index=event.block_index,
                )
            # content_block_stop for a non-tool block (text/thinking), pass through
            if block is None:
                return None
            return StreamEvent(
                kind=EventKind.TOOL_END,
                tool_kind=block["tool_kind"],
                tool_id=block["tool_id"],
                tool_name=block["name"],
                tool_args={},
                block_index=event.block_index,
            )

        return event


# ---------------------------------------------------------------------------
# Contour 3: Session Statistics
# ---------------------------------------------------------------------------

@dataclass
class SessionStats:
    tools_used: list[str] = field(default_factory=list)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read: int = 0
    total_cache_write: int = 0
    model: str | None = None
    start_time: float = 0.0
    num_turns: int = 0

    def record_turn_start(self, event: StreamEvent) -> None:
        if event.model:
            self.model = event.model
        self.total_input_tokens += event.input_tokens
        self.total_cache_read += event.cache_read_tokens
        self.total_cache_write += event.cache_write_tokens
        self.num_turns += 1

    def record_turn_end(self, event: StreamEvent) -> None:
        self.total_output_tokens += event.output_tokens

    def record_tool(self, tool_name: str) -> None:
        self.tools_used.append(tool_name)

    def record_result(self, event: StreamEvent) -> None:
        # The result event has authoritative totals; prefer them
        if event.input_tokens:
            self.total_input_tokens = event.input_tokens
        if event.output_tokens:
            self.total_output_tokens = event.output_tokens
        if event.cache_read_tokens:
            self.total_cache_read = event.cache_read_tokens
        if event.cache_write_tokens:
            self.total_cache_write = event.cache_write_tokens
        if event.num_turns:
            self.num_turns = event.num_turns

    def update(self, event: StreamEvent) -> None:
        if event.kind == EventKind.TURN_START:
            self.record_turn_start(event)
        elif event.kind == EventKind.TURN_END:
            self.record_turn_end(event)
        elif event.kind == EventKind.TOOL_END and event.tool_name:
            self.record_tool(event.tool_name)
        elif event.kind == EventKind.SESSION_RESULT:
            self.record_result(event)

    def summary(self) -> str:
        elapsed = time.time() - self.start_time if self.start_time else 0
        elapsed_str = _format_duration(int(elapsed * 1000))

        parts = [
            styled("--- Session Summary ---", BOLD),
        ]

        if self.model:
            parts.append(f"  Model: {styled(self.model, CYAN)}")

        parts.append(f"  Turns: {self.num_turns}")
        parts.append(f"  Duration: {elapsed_str}")

        token_line = f"  Tokens: {_format_tokens(self.total_input_tokens)} in, {_format_tokens(self.total_output_tokens)} out"
        if self.total_cache_read:
            token_line += f", {_format_tokens(self.total_cache_read)} cache-read"
        if self.total_cache_write:
            token_line += f", {_format_tokens(self.total_cache_write)} cache-write"
        parts.append(token_line)

        if self.tools_used:
            # Count tool usage
            counts: dict[str, int] = {}
            for t in self.tools_used:
                counts[t] = counts.get(t, 0) + 1
            sorted_tools = sorted(counts.items(), key=lambda x: -x[1])
            tool_summary = ", ".join(f"{name}({n})" for name, n in sorted_tools)
            parts.append(f"  Tools: {tool_summary}")

        return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Contour 4: Loop Domain Model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompletionPromise:
    """The phrase (wrapped in <promise> tags) that signals loop termination."""
    phrase: str

    @property
    def tag(self) -> str:
        return f"<promise>{self.phrase}</promise>"

    def fulfilled_by(self, text: str) -> bool:
        return self.tag in text


class TextAccumulator:
    """Collects prose text from stream events for post-iteration analysis."""

    def __init__(self) -> None:
        self._chunks: list[str] = []

    def feed(self, event: StreamEvent) -> None:
        if event.kind == EventKind.PROSE and event.text:
            self._chunks.append(event.text)

    def full_text(self) -> str:
        return "".join(self._chunks)

    def reset(self) -> None:
        self._chunks.clear()


@dataclass(frozen=True)
class IterationResult:
    """Outcome of one iteration: text captured, stats, whether promise was fulfilled."""
    iteration: int
    text: str
    stats: SessionStats
    promise_fulfilled: bool
    cost_usd: float
    duration_ms: int


@dataclass
class LoopSummary:
    """Aggregate stats across all iterations."""
    iterations_completed: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: int = 0
    promise_fulfilled: bool = False
    results: list[IterationResult] = field(default_factory=list)

    def record(self, result: IterationResult) -> None:
        self.iterations_completed += 1
        self.total_cost_usd += result.cost_usd
        self.total_duration_ms += result.duration_ms
        self.results.append(result)
        if result.promise_fulfilled:
            self.promise_fulfilled = True

    def summary(self) -> str:
        parts = [
            "",
            styled("=== Loop Summary ===", BOLD, GREEN if self.promise_fulfilled else YELLOW),
            f"  Iterations: {self.iterations_completed}",
            f"  Total cost: {styled(f'${self.total_cost_usd:.4f}', CYAN)}",
            f"  Total time: {_format_duration(self.total_duration_ms)}",
        ]
        if self.promise_fulfilled:
            parts.append(styled("  Status: COMPLETE", GREEN, BOLD))
        else:
            parts.append(styled("  Status: MAX ITERATIONS REACHED", YELLOW, BOLD))
        return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _render_tool_summary(event: StreamEvent) -> str:
    """Human-readable summary of a tool invocation's args."""
    args = event.tool_args or {}
    tk = event.tool_kind or ToolKind.OTHER

    if tk == ToolKind.READ:
        path = args.get("file_path", "?")
        offset = args.get("offset")
        limit = args.get("limit")
        suffix = ""
        if offset or limit:
            suffix = f" [{offset or 0}:{(offset or 0) + (limit or 0)}]"
        return _truncate(f"{path}{suffix}")

    if tk == ToolKind.WRITE:
        return _truncate(args.get("file_path", "?"))

    if tk == ToolKind.EDIT:
        path = args.get("file_path", "?")
        old = _first_line(args.get("old_string", ""), 40)
        new = _first_line(args.get("new_string", ""), 40)
        return _truncate(f'{path}  "{old}" -> "{new}"')

    if tk == ToolKind.BASH:
        cmd = args.get("command", "?")
        return _truncate(cmd)

    if tk == ToolKind.GLOB:
        pattern = args.get("pattern", "?")
        path = args.get("path", "")
        return _truncate(f"{pattern}" + (f" in {path}" if path else ""))

    if tk == ToolKind.GREP:
        pattern = args.get("pattern", "?")
        path = args.get("path", "")
        return _truncate(f"/{pattern}/" + (f" in {path}" if path else ""))

    if tk == ToolKind.WEB_FETCH:
        return _truncate(args.get("url", "?"))

    if tk == ToolKind.WEB_SEARCH:
        return _truncate(args.get("query", "?"))

    if tk == ToolKind.AGENT:
        desc = args.get("description", args.get("prompt", "?"))
        return _truncate(str(desc), 80)

    if tk == ToolKind.TASK_CREATE:
        return _truncate(args.get("subject", "?"), 80)

    if tk == ToolKind.TASK_UPDATE:
        tid = args.get("taskId", "?")
        status = args.get("status", "")
        return f"task {tid}" + (f" -> {status}" if status else "")

    if tk == ToolKind.ASK_USER:
        questions = args.get("questions", [])
        if questions:
            return _truncate(questions[0].get("question", "?"), 80)
        return "?"

    if tk == ToolKind.SKILL:
        return _truncate(args.get("skill", "?"))

    # OTHER / fallback
    try:
        return _truncate(json.dumps(args, ensure_ascii=False), 100)
    except (TypeError, ValueError):
        return "?"


def render(event: StreamEvent, config: Config, stats: SessionStats, rs: RenderState) -> str:
    """Given a domain event and mutable render state, return the string to display."""
    kind = event.kind

    if kind == EventKind.INIT:
        sid = event.session_id or ""
        return styled(f"[session {sid[:8]}]\n", GRAY)

    if kind == EventKind.TURN_START:
        rs.reset_turn()
        model = event.model or "unknown"
        parts = [styled(f"\n[{model}]", DIM)]
        if event.input_tokens:
            parts.append(styled(f" ({_format_tokens(event.input_tokens)} in)", GRAY))
        return "".join(parts) + "\n"

    if kind == EventKind.PROSE:
        text = event.text or ""
        if not text:
            return ""
        rs.turn_had_output = True
        rs.in_prose = True

        # Prefix each new line of prose with the robot marker
        out: list[str] = []
        for ch in text:
            if not rs.prose_line_started:
                out.append(styled(PROSE_PREFIX, CYAN))
                rs.prose_line_started = True
            out.append(ch)
            if ch == "\n":
                rs.prose_line_started = False
        return "".join(out)

    if kind == EventKind.THINKING:
        rs.is_thinking = True
        if config.show_thinking:
            return styled(event.text or "", GRAY, ITALIC)
        # Show a single thinking indicator per turn, not per delta
        if not rs.thinking_shown:
            rs.thinking_shown = True
            return styled(f"{THINKING_ICON} thinking...\n", DIM)
        return ""

    if kind == EventKind.TOOL_START:
        # End any open prose block
        prefix = ""
        if rs.in_prose and rs.prose_line_started:
            prefix = "\n"
            rs.prose_line_started = False
        rs.in_prose = False
        rs.turn_had_output = True
        name = event.tool_name or "?"
        return prefix + styled(f"\n{TOOL_ICON} {name} ", BOLD, YELLOW)

    if kind == EventKind.TOOL_END:
        if event.tool_args is not None:
            summary = _render_tool_summary(event)
            return styled(summary, DIM) + "\n"
        return "\n"

    if kind == EventKind.TOOL_RESULT:
        text = event.tool_result_text or ""
        if event.tool_is_error:
            preview = _first_line(text)
            return styled(f"ERROR: {preview}\n", RED)
        if not text.strip():
            return styled("  (empty)\n", GRAY)
        if config.show_tool_output:
            return styled(text, GRAY) + "\n"
        preview = _preview_block(text, max_lines=5)
        return styled(preview, GRAY) + "\n"

    if kind == EventKind.TURN_END:
        # Close any dangling prose line
        suffix = ""
        if rs.in_prose and rs.prose_line_started:
            suffix = "\n"
        rs.in_prose = False
        rs.prose_line_started = False

        reason = event.stop_reason or ""
        tokens = ""
        if event.output_tokens:
            tokens = f" {_format_tokens(event.output_tokens)} out"
        if reason == "end_turn":
            return suffix + styled(f"\n---{tokens}\n", GRAY)
        if reason == "tool_use":
            return suffix  # tool results follow, no separator needed
        return suffix + (styled(f"\n---{tokens} ({reason})\n", GRAY) if reason else "")

    if kind == EventKind.SESSION_RESULT:
        parts = ["\n"]
        if event.is_error:
            parts.append(styled("[ERROR] ", RED, BOLD))
        else:
            parts.append(styled("[DONE] ", GREEN, BOLD))

        if event.duration_ms:
            parts.append(f"{_format_duration(event.duration_ms)} ")
        if event.num_turns:
            parts.append(f"{event.num_turns} turns ")
        if event.cost_usd:
            parts.append(styled(f"${event.cost_usd:.4f}", CYAN))

        parts.append("\n")
        return "".join(parts)

    if kind == EventKind.UNKNOWN:
        if config.verbose and event.raw:
            try:
                raw_str = json.dumps(event.raw, ensure_ascii=False)
                return styled(f"[?] {_truncate(raw_str, 200)}\n", GRAY)
            except (TypeError, ValueError):
                return ""
        return ""

    return ""


# ---------------------------------------------------------------------------
# Event processing pipeline (shared between render and loop modes)
# ---------------------------------------------------------------------------

def process_event_line(
    line: str,
    config: Config,
    stats: SessionStats,
    accumulator: BlockAccumulator,
    rs: RenderState,
    text_accumulator: TextAccumulator | None = None,
) -> None:
    """Parse one JSONL line, feed through accumulator, render, and emit to stdout.
    Optionally feeds prose into a TextAccumulator for loop mode."""
    stripped = line.strip()
    if not stripped:
        return

    event = parse_line(stripped, verbose=config.verbose)
    if event is None:
        return

    def _emit(ev: StreamEvent) -> None:
        if text_accumulator is not None:
            text_accumulator.feed(ev)
        output = render(ev, config, stats, rs)
        if output:
            sys.stdout.write(output)
            sys.stdout.flush()

    # Batch mode: assistant messages with content blocks to unpack
    if (event.kind == EventKind.TURN_START
            and event.raw and isinstance(event.raw, dict)
            and "content" in event.raw):
        stats.update(event)
        _emit(event)

        for sub_event in unpack_assistant_content(event.raw):
            stats.update(sub_event)
            _emit(sub_event)

        if event.stop_reason:
            end_event = StreamEvent(
                kind=EventKind.TURN_END,
                stop_reason=event.stop_reason,
                output_tokens=event.output_tokens,
            )
            stats.update(end_event)
            _emit(end_event)
        return

    # Streaming mode: use block accumulator
    resolved = accumulator.feed(event)
    if resolved is None:
        return

    stats.update(resolved)
    _emit(resolved)


# ---------------------------------------------------------------------------
# Loop orchestration
# ---------------------------------------------------------------------------

@dataclass
class LoopConfig:
    prompt_file: str = ""
    completion_phrase: str = "SKILL COMPLETE"
    max_iterations: int = 50
    working_dir: str = "."
    show_thinking: bool = False
    verbose: bool = False


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    """Kill the subprocess and its entire process group, then reap."""
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def run_iteration(
    iteration: int,
    loop_config: LoopConfig,
    render_config: Config,
    promise: CompletionPromise,
) -> IterationResult:
    """Spawn one claude subprocess, render live, capture text, return result."""
    prompt_text = open(loop_config.prompt_file).read()

    cmd = [
        "claude", "-p",
        "--output-format", "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
        "--include-partial-messages",
        prompt_text,
    ]

    stats = SessionStats(start_time=time.time())
    accumulator = BlockAccumulator()
    rs = RenderState()
    text_acc = TextAccumulator()

    # Own session so Ctrl-C doesn't propagate to claude directly.
    # We manage its lifecycle ourselves.
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=loop_config.working_dir,
        start_new_session=True,
    )

    cost_usd = 0.0
    duration_ms = 0

    # Reader thread drains subprocess stdout into a queue so the main
    # thread stays interruptible by KeyboardInterrupt. Without this,
    # readline() blocks in C and swallows SIGINT on macOS.
    line_queue: Queue[bytes | None] = Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw_line in iter(proc.stdout.readline, b""):
                line_queue.put(raw_line)
        finally:
            line_queue.put(None)  # sentinel: EOF

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        while True:
            # Short timeout lets the main thread check for KeyboardInterrupt
            try:
                raw_line = line_queue.get(timeout=0.1)
            except Empty:
                continue
            if raw_line is None:
                break

            decoded = raw_line.decode("utf-8", errors="replace")
            stripped = decoded.strip()

            # Sniff cost/duration from result events before full processing
            if stripped:
                try:
                    raw = json.loads(stripped)
                    if isinstance(raw, dict) and raw.get("type") == "result":
                        cost_usd = raw.get("cost_usd", 0.0)
                        duration_ms = raw.get("duration_ms", 0)
                except (json.JSONDecodeError, ValueError):
                    pass

            process_event_line(
                decoded, render_config, stats, accumulator, rs, text_acc,
            )
    except KeyboardInterrupt:
        _kill_proc_tree(proc)
        raise
    finally:
        if proc.poll() is None:
            _kill_proc_tree(proc)

    full_text = text_acc.full_text()
    fulfilled = promise.fulfilled_by(full_text)

    return IterationResult(
        iteration=iteration,
        text=full_text,
        stats=stats,
        promise_fulfilled=fulfilled,
        cost_usd=cost_usd,
        duration_ms=duration_ms,
    )


def run_loop(loop_config: LoopConfig) -> int:
    """Drive iterations until completion promise or max iterations. Returns exit code."""
    # Validate prompt file exists
    if not os.path.isfile(loop_config.prompt_file):
        sys.stderr.write(f"Error: prompt file not found: {loop_config.prompt_file}\n")
        return 1

    promise = CompletionPromise(loop_config.completion_phrase)
    render_config = Config(
        show_thinking=loop_config.show_thinking,
        verbose=loop_config.verbose,
    )

    global _no_color
    _no_color = render_config.no_color

    loop_summary = LoopSummary()

    # Header
    sys.stdout.write(styled("=== Ralph Loop ===\n", BOLD))
    sys.stdout.write(f"  Prompt     : {loop_config.prompt_file}\n")
    sys.stdout.write(f"  Completion : {promise.tag}\n")
    sys.stdout.write(f"  Max iters  : {loop_config.max_iterations}\n")
    sys.stdout.write(f"  Working dir: {loop_config.working_dir}\n")
    sys.stdout.write("\n")
    sys.stdout.flush()

    try:
        for i in range(1, loop_config.max_iterations + 1):
            # Iteration header
            ts = time.strftime("%H:%M:%S")
            sys.stdout.write(styled("──────────────────────────────────────\n", DIM))
            sys.stdout.write(
                f"[Ralph Loop] Iteration {i} / {loop_config.max_iterations}  "
                + styled(ts, DIM) + "\n"
            )
            sys.stdout.write(styled("──────────────────────────────────────\n", DIM))
            sys.stdout.flush()

            result = run_iteration(i, loop_config, render_config, promise)
            loop_summary.record(result)

            sys.stdout.write("\n")
            sys.stdout.flush()

            if result.promise_fulfilled:
                sys.stdout.write(
                    styled(f"\n=== COMPLETE (iteration {i}) ===\n", GREEN, BOLD)
                )
                break
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        sys.stdout.write(styled("[interrupted]\n", YELLOW))

    sys.stdout.write(loop_summary.summary())
    sys.stdout.flush()

    return 0 if loop_summary.promise_fulfilled else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ralph Loop Harness: iterative Claude runner + stream renderer.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- render subcommand ---
    render_parser = subparsers.add_parser(
        "render",
        help="Render Claude Code stream-json from stdin (original behavior)",
    )
    render_parser.add_argument("--show-thinking", action="store_true",
                               help="Display thinking block content")
    render_parser.add_argument("--no-color", action="store_true",
                               help="Disable ANSI color codes")
    render_parser.add_argument("--verbose", action="store_true",
                               help="Show raw JSON for unrecognized events")
    render_parser.add_argument("--show-tool-output", action="store_true",
                               help="Show full tool result content")

    # --- loop subcommand ---
    loop_parser = subparsers.add_parser(
        "loop",
        help="Run Claude iteratively until a completion promise is detected",
    )
    loop_parser.add_argument("--prompt", required=True,
                             help="Path to the prompt markdown file")
    loop_parser.add_argument("--completion-phrase", default="SKILL COMPLETE",
                             help="Phrase inside <promise> tags that signals completion (default: SKILL COMPLETE)")
    loop_parser.add_argument("--max-iterations", type=int, default=50,
                             help="Maximum number of iterations (default: 50)")
    loop_parser.add_argument("--working-dir", default=".",
                             help="Working directory for claude subprocess (default: .)")
    loop_parser.add_argument("--show-thinking", action="store_true",
                             help="Display thinking block content")
    loop_parser.add_argument("--verbose", action="store_true",
                             help="Show raw JSON for unrecognized events")

    return parser.parse_args()


def main_render(args: argparse.Namespace) -> None:
    """Original render mode: read JSONL from stdin, render to stdout."""
    config = Config(
        show_thinking=getattr(args, "show_thinking", False),
        no_color=getattr(args, "no_color", False),
        verbose=getattr(args, "verbose", False),
        show_tool_output=getattr(args, "show_tool_output", False),
    )

    global _no_color
    _no_color = config.no_color

    stats = SessionStats(start_time=time.time())
    accumulator = BlockAccumulator()
    rs = RenderState()

    try:
        while True:
            line = sys.stdin.readline()
            if not line:
                break
            process_event_line(line, config, stats, accumulator, rs)
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        sys.stdout.write(styled("[interrupted]\n", YELLOW))

    sys.stdout.write("\n")
    sys.stdout.write(stats.summary())
    sys.stdout.flush()


def main() -> None:
    args = parse_args()

    if args.command == "loop":
        loop_config = LoopConfig(
            prompt_file=args.prompt,
            completion_phrase=args.completion_phrase,
            max_iterations=args.max_iterations,
            working_dir=args.working_dir,
            show_thinking=args.show_thinking,
            verbose=args.verbose,
        )
        sys.exit(run_loop(loop_config))
    elif args.command == "render":
        main_render(args)
    else:
        # No subcommand: if stdin is piped, default to render mode
        if not sys.stdin.isatty():
            main_render(args)
        else:
            print("Usage: claude-ralph-harness {render,loop} [options]")
            print("       claude-ralph-harness loop --prompt PROMPT.md [--max-iterations 50]")
            print("       claude ... | claude-ralph-harness [render] [--show-thinking]")
            sys.exit(1)


if __name__ == "__main__":
    main()
