from __future__ import annotations

import pytest

from zero_agent.llm.types import Message
from zero_agent.memory.conversation import ConversationMemory


class TestConversationMemory:
    @pytest.fixture
    def memory(self) -> ConversationMemory:
        return ConversationMemory()

    @pytest.mark.asyncio
    async def test_add_and_get(self, memory: ConversationMemory) -> None:
        msg = Message(role="user", content="Hello")
        await memory.add(msg)
        messages = await memory.get()
        assert len(messages) == 1
        assert messages[0].content == "Hello"

    @pytest.mark.asyncio
    async def test_clear(self, memory: ConversationMemory) -> None:
        await memory.add(Message(role="user", content="Hello"))
        await memory.clear()
        messages = await memory.get()
        assert len(messages) == 0

    @pytest.mark.asyncio
    async def test_multiple_messages(self, memory: ConversationMemory) -> None:
        await memory.add(Message(role="user", content="Hi"))
        await memory.add(Message(role="assistant", content="Hello!"))
        messages = await memory.get()
        assert len(messages) == 2