from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from zero_agent.llm.types import LLMResponse, Message, ToolDefinition


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """Send a chat completion request and return the full response."""
        ...

    @abstractmethod
    async def chat_stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> AsyncIterator[LLMResponse]:
        """Stream chat completion chunks."""
        ...

    @abstractmethod
    async def get_context_window(self) -> int:
        """Return the model's maximum context window size in tokens."""
        ...