from __future__ import annotations

from zero_agent.llm.types import Message
from zero_agent.memory.base import BaseMemory


class ConversationMemory(BaseMemory):
    """Simple in-memory conversation history."""

    def __init__(self) -> None:
        self._messages: list[Message] = []

    async def add(self, message: Message) -> None:
        self._messages.append(message)

    async def get(self) -> list[Message]:
        return list(self._messages)

    async def clear(self) -> None:
        self._messages.clear()