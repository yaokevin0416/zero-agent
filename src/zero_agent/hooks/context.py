from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from zero_agent.llm.types import LLMResponse, Message

if TYPE_CHECKING:
    from zero_agent.hooks.agent_state import AgentState

HookInput = str | list[Message] | dict[str, Any]
HookOutput = str | LLMResponse | None


@dataclass
class HookContext:
    """Unified context passed through every hook pipeline.

    All lifecycle events share the same context type.  Event-specific
    payloads are carried via ``input`` / ``output``, while
    :attr:`agent_state` carries the full runtime snapshot so hooks have
    complete visibility.

    Event type reference
    --------------------
    +------------------+---------------------------+-----------------------+
    | event_name       | ctx.input                 | ctx.output            |
    +==================+===========================+=======================+
    | on_user_message  | ``str`` (prompt)          | —                     |
    | on_llm_call      | ``list[Message]``         | ``LLMResponse``       |
    | on_llm_chunk     | ``list[Message]``         | ``LLMResponse``       |
    | on_tool_call     | ``dict`` (kwargs)         | ``str`` (result)      |
    | on_agent_end     | ``str`` (prompt)          | ``str`` (result)      |
    +------------------+---------------------------+-----------------------+

    ``on_user_message`` only has ``input`` populated.  All other events
    have both ``input`` and ``output``.  Hooks can mutate either to
    influence downstream behaviour.

    Typed accessors
    ---------------
    Several properties offer narrower types for common event patterns::

        ctx.user_message   # on_user_message
        ctx.messages       # on_llm_call / on_llm_chunk
        ctx.response       # on_llm_call / on_llm_chunk
        ctx.tool_args      # on_tool_call
        ctx.tool_result    # on_tool_call
        ctx.final_result   # on_agent_end
    """

    agent_id: str
    run_id: str
    event_name: str

    input: HookInput = None
    output: HookOutput = None

    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    agent_state: AgentState | None = None
    cancelled: bool = False

    # ── Typed accessors ─────────────────────────────────────────

    @property
    def user_message(self) -> str:
        """User's input text.  Relevant for ``on_user_message``."""
        return self.input  # type: ignore[return-value]

    @property
    def messages(self) -> list[Message]:
        """Conversation messages.  Relevant for ``on_llm_call``
        and ``on_llm_chunk``."""
        return self.input  # type: ignore[return-value]

    @property
    def response(self) -> LLMResponse:
        """LLM response.  Relevant for ``on_llm_call`` and
        ``on_llm_chunk``."""
        return self.output  # type: ignore[return-value]

    @property
    def tool_args(self) -> dict[str, Any]:
        """Tool keyword arguments.  Relevant for ``on_tool_call``."""
        return self.input  # type: ignore[return-value]

    @property
    def tool_result(self) -> str:
        """Tool execution result.  Relevant for ``on_tool_call``."""
        return self.output  # type: ignore[return-value]

    @property
    def final_result(self) -> str:
        """Agent final output text.  Relevant for ``on_agent_end``."""
        return self.output  # type: ignore[return-value]
