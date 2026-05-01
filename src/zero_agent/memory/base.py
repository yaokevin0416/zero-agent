from __future__ import annotations

from abc import ABC, abstractmethod

from zero_agent.llm.types import Message


class BaseMemory(ABC):
    """Abstract base class for conversation memory backends."""

    @abstractmethod
    async def add(self, message: Message) -> None:
        """Append a message to the conversation history."""
        ...

    @abstractmethod
    async def get(self) -> list[Message]:
        """Return the full conversation history."""
        ...

    @abstractmethod
    async def clear(self) -> None:
        """Clear all stored messages."""
        ...