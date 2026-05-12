from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal


class LLMEventType(Enum):
    """Lifecycle event types for streaming :class:`LLMResponse` chunks.

    Each event type maps to a dedicated field on :class:`LLMResponse`:

    +---------------------+-----------------------------+
    | event_type          | LLMResponse field           |
    +=====================+=============================+
    | MESSAGE_START       | (boundary marker)           |
    | MESSAGE_END         | ``finish_reason``           |
    | REASONING_START     | (boundary marker)           |
    | REASONING_CHUNK     | ``reasoning_content``       |
    | REASONING_END       | (boundary marker)           |
    | CONTENT_START       | (boundary marker)           |
    | CONTENT_CHUNK       | ``content``                 |
    | CONTENT_END         | (boundary marker)           |
    | TOOL_CALL_START     | (boundary marker)           |
    | TOOL_CALL_END       | ``tool_calls``              |
    | TOOL_RESULT         | ``tool_result``             |
    | AGENT_ERROR         | ``error``                   |
    | USAGE               | ``usage``                   |
    +---------------------+-----------------------------+
    """

    MESSAGE_START = "message_start"
    MESSAGE_END = "message_end"
    REASONING_START = "reasoning_start"
    REASONING_CHUNK = "reasoning_chunk"
    REASONING_END = "reasoning_end"
    CONTENT_START = "content_start"
    CONTENT_CHUNK = "content_chunk"
    CONTENT_END = "content_end"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_END = "tool_call_end"
    TOOL_RESULT = "tool_result"
    AGENT_ERROR = "agent_error"
    USAGE = "usage"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON string


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict  # JSON Schema


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class LLMResponse:
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_result: str | None = None
    error: str | None = None
    finish_reason: str = ""
    usage: Usage | None = None
    event_type: LLMEventType | None = None