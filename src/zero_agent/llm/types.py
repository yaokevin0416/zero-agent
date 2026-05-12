from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal


class LLMEventType(Enum):
    """Lifecycle event types for streaming :class:`LLMResponse` chunks.

    * ``MESSAGE_START`` / ``MESSAGE_END`` — boundaries of a single LLM
      streaming response.
    * ``REASONING_START`` / ``REASONING_CHUNK`` / ``REASONING_END`` —
      reasoning/thinking block lifecycle (e.g. chain-of-thought).
    * ``CONTENT_START`` / ``CONTENT_CHUNK`` / ``CONTENT_END`` —
      final text content block lifecycle.
    * ``TOOL_CALL_START`` / ``TOOL_CALL_END`` —
      tool-call block lifecycle.
    * ``USAGE`` — token-usage statistics available at stream completion.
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
    tool_calls: list[ToolCall] | None = None
    finish_reason: str = ""
    usage: Usage | None = None
    reasoning_content: str | None = None
    event_type: LLMEventType | None = None