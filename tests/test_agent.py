from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from zero_agent.agent.react import ReActAgent
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMEventType, LLMResponse, Message, ToolCall, ToolDefinition, Usage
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
        resp = await self.chat(messages, tools=tools)
        if resp.tool_calls:
            resp.event_type = LLMEventType.TOOL_CALL_END
        elif resp.reasoning_content:
            resp.event_type = LLMEventType.REASONING_CHUNK
        elif resp.content:
            resp.event_type = LLMEventType.CONTENT_CHUNK
        yield resp

    async def get_context_window(self) -> int:
        return 128000


class TestReActAgent:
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
            LLMResponse(content="The answer is 5.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools)
        result = await agent.run("What is 2 + 3?")
        assert "The answer is 5." in result

    @pytest.mark.asyncio
    async def test_max_iterations(self) -> None:
        """Agent stops after max iterations."""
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
