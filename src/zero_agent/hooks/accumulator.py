from __future__ import annotations

from dataclasses import dataclass, field

from zero_agent.llm.types import LLMEventType, LLMResponse, ToolCall


@dataclass
class Accumulator:
    """Accumulates streaming LLM response chunks into a complete result.

    Tracks ``content``, ``reasoning``, and ``tool_calls`` across an
    async stream iteration.  Call :meth:`update` for each chunk and
    read the fields after the stream completes.

    Use :meth:`reset` to reuse the same instance for the next iteration.
    """

    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] | None = None

    _pending_tool_calls: dict[int, ToolCall] = field(default_factory=dict, repr=False)

    def update(self, chunk: LLMResponse) -> None:
        """Accumulate *chunk* based on its ``event_type``."""
        et = chunk.event_type
        if et == LLMEventType.CONTENT_CHUNK and chunk.content:
            self.content += chunk.content
        elif et == LLMEventType.REASONING_CHUNK and chunk.reasoning_content:
            self.reasoning += chunk.reasoning_content
        elif et == LLMEventType.TOOL_CALL_END and chunk.tool_calls:
            self.tool_calls = chunk.tool_calls

    def reset(self) -> None:
        """Clear accumulated state for the next iteration."""
        self.content = ""
        self.reasoning = ""
        self.tool_calls = None
        self._pending_tool_calls.clear()
