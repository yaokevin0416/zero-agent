from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from zero_agent.llm.types import LLMResponse, Message


class EventType(Enum):
    AGENT_START = "agent_start"
    AGENT_END = "agent_end"
    LLM_BEFORE = "llm_before"
    LLM_AFTER = "llm_after"
    TOOL_BEFORE = "tool_before"
    TOOL_AFTER = "tool_after"
    TOOL_ERROR = "tool_error"


@dataclass
class AgentStartContext:
    prompt: str


@dataclass
class AgentEndContext:
    prompt: str
    result: str


@dataclass
class LLMBeforeContext:
    messages: list[Message]


@dataclass
class LLMAfterContext:
    messages: list[Message]
    response: LLMResponse


@dataclass
class ToolBeforeContext:
    tool_name: str
    arguments: dict
    tool_call_id: str


@dataclass
class ToolAfterContext:
    tool_name: str
    arguments: dict
    result: str
    tool_call_id: str


@dataclass
class ToolErrorContext:
    tool_name: str
    arguments: dict
    error: Exception
    tool_call_id: str


type Context = (
    AgentStartContext
    | AgentEndContext
    | LLMBeforeContext
    | LLMAfterContext
    | ToolBeforeContext
    | ToolAfterContext
    | ToolErrorContext
)