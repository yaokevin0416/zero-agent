from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from zero_agent.agent.react import ReActAgent
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition, Usage
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.registry import ToolRegistry


class MockLLM(BaseLLM):
    """Deterministic mock LLM for testing the ReAct loop."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._call_index = 0

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        resp = self._responses[self._call_index]
        self._call_index += 1
        return resp

    async def chat_stream(self, messages: list[Message], *, tools: list[ToolDefinition] | None = None) -> AsyncIterator[LLMResponse]:
        yield await self.chat(messages, tools=tools)

    async def get_context_window(self) -> int:
        return 128000
    @pytest.mark.asyncio
    async def test_simple_response(self) -> None:
        """When the LLM responds without tool calls, return content directly."""
        llm = MockLLM([
            LLMResponse(content="Hello!", finish_reason="stop"),
        ])
        agent = ReActAgent(llm=llm)
        result = await agent.run("Hi")
        assert result == "Hello!"

    @pytest.mark.asyncio
    async def test_tool_call_then_answer(self) -> None:
        """Agent calls a tool, gets result, then returns final answer."""
        llm = MockLLM([
            # First call: LLM requests a tool call
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments='{"expression": "2 + 3"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            # Second call: LLM returns final answer
            LLMResponse(content="The answer is 5.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools)
        result = await agent.run("What is 2 + 3?")
        assert result == "The answer is 5."

    @pytest.mark.asyncio
    async def test_max_iterations(self) -> None:
        """Agent stops after max iterations."""
        # LLM always requests a tool call, never finishes.
        infinite_tool_call = LLMResponse(
            content="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="calculator",
                    arguments='{"expression": "1+1"}',
                )
            ],
            finish_reason="tool_calls",
        )
        llm = MockLLM([infinite_tool_call] * 20)
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, max_iterations=2)
        result = await agent.run("Keep calculating")
        assert "maximum iterations" in result