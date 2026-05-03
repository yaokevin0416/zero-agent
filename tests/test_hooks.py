from __future__ import annotations

import asyncio

import pytest

from zero_agent.agent.react import ReActAgent
from zero_agent.hooks.registry import HookAbort, HookRegistry
from zero_agent.hooks.types import (
    AgentEndContext,
    AgentStartContext,
    EventType,
    LLMAfterContext,
    LLMBeforeContext,
    ToolAfterContext,
    ToolBeforeContext,
    ToolErrorContext,
)
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.registry import ToolRegistry


class MockLLM(BaseLLM):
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

    async def chat_stream(self, messages: list[Message], **kwargs):
        raise NotImplementedError


# ------------------------------------------------------------------
# HookRegistry unit tests
# ------------------------------------------------------------------


class TestHookRegistry:
    def test_register_and_emit(self):
        registry = HookRegistry()
        received = []

        async def hook(ctx):
            received.append(ctx)

        registry.on(EventType.AGENT_START, hook)
        assert registry.has_hooks(EventType.AGENT_START)
        ctx = AgentStartContext(prompt="hi")
        asyncio.get_event_loop().run_until_complete(registry.emit(EventType.AGENT_START, ctx))
        assert len(received) == 1
        assert received[0].prompt == "hi"

    def test_decorator_registration(self):
        registry = HookRegistry()
        received = []

        @registry.on(EventType.AGENT_END)
        async def hook(ctx):
            received.append(ctx)

        assert registry.has_hooks(EventType.AGENT_END)
        ctx = AgentEndContext(prompt="hi", result="bye")
        asyncio.get_event_loop().run_until_complete(registry.emit(EventType.AGENT_END, ctx))
        assert len(received) == 1

    def test_off_removes_hook(self):
        registry = HookRegistry()

        async def hook(ctx):
            pass

        registry.on(EventType.AGENT_START, hook)
        registry.off(EventType.AGENT_START, hook)
        assert not registry.has_hooks(EventType.AGENT_START)

    def test_off_missing_hook_is_noop(self):
        registry = HookRegistry()

        async def hook(ctx):
            pass

        registry.off(EventType.AGENT_START, hook)

    def test_clear_specific_event(self):
        registry = HookRegistry()

        async def hook(ctx):
            pass

        registry.on(EventType.AGENT_START, hook)
        registry.on(EventType.AGENT_END, hook)
        registry.clear(EventType.AGENT_START)
        assert not registry.has_hooks(EventType.AGENT_START)
        assert registry.has_hooks(EventType.AGENT_END)

    def test_clear_all_events(self):
        registry = HookRegistry()

        async def hook(ctx):
            pass

        registry.on(EventType.AGENT_START, hook)
        registry.on(EventType.AGENT_END, hook)
        registry.clear()
        assert not registry.has_hooks(EventType.AGENT_START)
        assert not registry.has_hooks(EventType.AGENT_END)

    def test_multiple_hooks_executed_in_order(self):
        registry = HookRegistry()
        order = []

        async def hook1(ctx):
            order.append(1)

        async def hook2(ctx):
            order.append(2)

        registry.on(EventType.AGENT_START, hook1)
        registry.on(EventType.AGENT_START, hook2)
        asyncio.get_event_loop().run_until_complete(
            registry.emit(EventType.AGENT_START, AgentStartContext(prompt=""))
        )
        assert order == [1, 2]

    def test_emit_with_no_hooks_is_noop(self):
        registry = HookRegistry()
        asyncio.get_event_loop().run_until_complete(
            registry.emit(EventType.AGENT_START, AgentStartContext(prompt=""))
        )

    def test_hook_abort_stops_further_hooks(self):
        registry = HookRegistry()
        order = []

        async def hook1(ctx):
            order.append(1)
            raise HookAbort("stop")

        async def hook2(ctx):
            order.append(2)

        registry.on(EventType.AGENT_START, hook1)
        registry.on(EventType.AGENT_START, hook2)
        with pytest.raises(HookAbort):
            asyncio.get_event_loop().run_until_complete(
                registry.emit(EventType.AGENT_START, AgentStartContext(prompt=""))
            )
        assert order == [1]


# ------------------------------------------------------------------
# Agent integration tests
# ------------------------------------------------------------------


class TestAgentHooksIntegration:
    @pytest.mark.asyncio
    async def test_no_hooks_agent_behaves_normally(self):
        llm = MockLLM([LLMResponse(content="Hello!", finish_reason="stop")])
        agent = ReActAgent(llm=llm)
        result = await agent.run("Hi")
        assert result == "Hello!"

    @pytest.mark.asyncio
    async def test_agent_start_hook(self):
        hooks = HookRegistry()
        captured_prompts = []

        async def on_start(ctx: AgentStartContext):
            captured_prompts.append(ctx.prompt)

        hooks.on(EventType.AGENT_START, on_start)

        llm = MockLLM([LLMResponse(content="Hi there!", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        await agent.run("Hello")
        assert captured_prompts == ["Hello"]

    @pytest.mark.asyncio
    async def test_agent_start_hook_can_modify_prompt(self):
        hooks = HookRegistry()

        async def on_start(ctx: AgentStartContext):
            ctx.prompt = "modified prompt"

        hooks.on(EventType.AGENT_START, on_start)

        llm = MockLLM([LLMResponse(content="response", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("original")
        assert result == "response"

    @pytest.mark.asyncio
    async def test_agent_start_hook_abort(self):
        hooks = HookRegistry()

        async def on_start(ctx: AgentStartContext):
            raise HookAbort("blocked at start")

        hooks.on(EventType.AGENT_START, on_start)

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("Hi")
        assert result == "blocked at start"

    @pytest.mark.asyncio
    async def test_agent_end_hook(self):
        hooks = HookRegistry()
        end_results = []

        async def on_end(ctx: AgentEndContext):
            end_results.append(ctx.result)

        hooks.on(EventType.AGENT_END, on_end)

        llm = MockLLM([LLMResponse(content="final answer", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        await agent.run("Q")
        assert end_results == ["final answer"]

    @pytest.mark.asyncio
    async def test_agent_end_hook_can_modify_result(self):
        hooks = HookRegistry()

        async def on_end(ctx: AgentEndContext):
            ctx.result = "modified result"

        hooks.on(EventType.AGENT_END, on_end)

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("Q")
        assert result == "modified result"

    @pytest.mark.asyncio
    async def test_llm_before_hook(self):
        hooks = HookRegistry()
        captured_messages = []

        async def on_llm_before(ctx: LLMBeforeContext):
            captured_messages.append(list(ctx.messages))

        hooks.on(EventType.LLM_BEFORE, on_llm_before)

        llm = MockLLM([LLMResponse(content="ok", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        await agent.run("test")
        assert len(captured_messages) == 1
        assert captured_messages[0][0].role == "system"

    @pytest.mark.asyncio
    async def test_llm_before_hook_abort(self):
        hooks = HookRegistry()

        async def on_llm_before(ctx: LLMBeforeContext):
            raise HookAbort("LLM blocked")

        hooks.on(EventType.LLM_BEFORE, on_llm_before)

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("Q")
        assert result == "LLM blocked"

    @pytest.mark.asyncio
    async def test_llm_after_hook(self):
        hooks = HookRegistry()
        responses = []

        async def on_llm_after(ctx: LLMAfterContext):
            responses.append(ctx.response)

        hooks.on(EventType.LLM_AFTER, on_llm_after)

        llm = MockLLM([LLMResponse(content="hello", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        await agent.run("Q")
        assert len(responses) == 1
        assert responses[0].content == "hello"

    @pytest.mark.asyncio
    async def test_llm_after_hook_can_modify_response(self):
        hooks = HookRegistry()

        async def on_llm_after(ctx: LLMAfterContext):
            ctx.response = LLMResponse(content="overridden", finish_reason="stop")

        hooks.on(EventType.LLM_AFTER, on_llm_after)

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("Q")
        assert result == "overridden"

    @pytest.mark.asyncio
    async def test_tool_before_hook(self):
        hooks = HookRegistry()
        tool_calls = []

        async def on_tool_before(ctx: ToolBeforeContext):
            tool_calls.append((ctx.tool_name, dict(ctx.arguments)))

        hooks.on(EventType.TOOL_BEFORE, on_tool_before)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "2+2"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        await agent.run("calc")
        assert tool_calls == [("calculator", {"expression": "2+2"})]

    @pytest.mark.asyncio
    async def test_tool_before_hook_can_modify_arguments(self):
        hooks = HookRegistry()

        async def on_tool_before(ctx: ToolBeforeContext):
            ctx.arguments = {"expression": "10 * 10"}

        hooks.on(EventType.TOOL_BEFORE, on_tool_before)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "2+2"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="The answer is 100.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        result = await agent.run("calc")
        assert "The answer is 100." in result

    @pytest.mark.asyncio
    async def test_tool_before_hook_abort(self):
        hooks = HookRegistry()

        async def on_tool_before(ctx: ToolBeforeContext):
            raise HookAbort("tool blocked")

        hooks.on(EventType.TOOL_BEFORE, on_tool_before)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "2+2"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Final", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        result = await agent.run("calc")
        assert "Final" in result
        assert "tool blocked" in (await agent.memory.get())[-2].content or "tool blocked" in (await agent.memory.get())[-1].content

    @pytest.mark.asyncio
    async def test_tool_after_hook(self):
        hooks = HookRegistry()
        results = []

        async def on_tool_after(ctx: ToolAfterContext):
            results.append(ctx.result)

        hooks.on(EventType.TOOL_AFTER, on_tool_after)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "3+4"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="7", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        await agent.run("calc")
        assert len(results) == 1
        assert "7" in results[0]

    @pytest.mark.asyncio
    async def test_tool_after_hook_can_modify_result(self):
        hooks = HookRegistry()

        async def on_tool_after(ctx: ToolAfterContext):
            ctx.result = "OVERRIDDEN"

        hooks.on(EventType.TOOL_AFTER, on_tool_after)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="done", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        await agent.run("calc")
        messages = await agent.memory.get()
        tool_msg = [m for m in messages if m.role == "tool"][0]
        assert tool_msg.content == "OVERRIDDEN"

    @pytest.mark.asyncio
    async def test_tool_error_hook(self):
        hooks = HookRegistry()
        errors = []

        async def on_tool_error(ctx: ToolErrorContext):
            errors.append(str(ctx.error))

        hooks.on(EventType.TOOL_ERROR, on_tool_error)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "2+2"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="done", finish_reason="stop"),
        ])

        class FailingCalculator(CalculatorTool):
            async def execute(self, **kwargs):
                raise ValueError("calc failed")

        tools = ToolRegistry()
        tools.register(FailingCalculator())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        await agent.run("calc")
        assert len(errors) == 1
        assert "calc failed" in errors[0]

    @pytest.mark.asyncio
    async def test_full_pipeline_hooks_order(self):
        hooks = HookRegistry()
        order = []

        async def on_start(ctx: AgentStartContext):
            order.append("start")

        async def on_llm_before(ctx: LLMBeforeContext):
            order.append("llm_before")

        async def on_llm_after(ctx: LLMAfterContext):
            order.append("llm_after")

        async def on_tool_before(ctx: ToolBeforeContext):
            order.append("tool_before")

        async def on_tool_after(ctx: ToolAfterContext):
            order.append("tool_after")

        async def on_end(ctx: AgentEndContext):
            order.append("end")

        hooks.on(EventType.AGENT_START, on_start)
        hooks.on(EventType.LLM_BEFORE, on_llm_before)
        hooks.on(EventType.LLM_AFTER, on_llm_after)
        hooks.on(EventType.TOOL_BEFORE, on_tool_before)
        hooks.on(EventType.TOOL_AFTER, on_tool_after)
        hooks.on(EventType.AGENT_END, on_end)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="The answer is 2.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        await agent.run("calc")
        assert order == [
            "start",
            "llm_before",
            "llm_after",
            "tool_before",
            "tool_after",
            "llm_before",
            "llm_after",
            "end",
        ]

    @pytest.mark.asyncio
    async def test_max_iterations_triggers_agent_end(self):
        hooks = HookRegistry()
        end_results = []

        async def on_end(ctx: AgentEndContext):
            end_results.append(ctx.result)

        hooks.on(EventType.AGENT_END, on_end)

        infinite_tool_call = LLMResponse(
            content="",
            tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
            finish_reason="tool_calls",
        )
        llm = MockLLM([infinite_tool_call] * 20)
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, max_iterations=2, hooks=hooks)
        await agent.run("loop")
        assert len(end_results) == 1
        assert "maximum iterations" in end_results[0]

    @pytest.mark.asyncio
    async def test_stream_agent_start_abort(self):
        hooks = HookRegistry()

        async def on_start(ctx: AgentStartContext):
            raise HookAbort("stream blocked")

        hooks.on(EventType.AGENT_START, on_start)

        llm = MockLLM([LLMResponse(content="x", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        chunks = []
        async for chunk in agent.stream("hi"):
            chunks.append(chunk)
        assert chunks == ["stream blocked"]

    @pytest.mark.asyncio
    async def test_stream_tool_hooks(self):
        hooks = HookRegistry()
        after_results = []

        async def on_tool_after(ctx: ToolAfterContext):
            after_results.append(ctx.result)

        hooks.on(EventType.TOOL_AFTER, on_tool_after)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "5+5"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="10", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        chunks = []
        async for chunk in agent.stream("calc"):
            chunks.append(chunk)
        assert len(after_results) == 1
        assert "10" in after_results[0]

    @pytest.mark.asyncio
    async def test_hook_abort_in_after_event_is_swallowed(self):
        hooks = HookRegistry()

        async def on_end(ctx: AgentEndContext):
            raise HookAbort("should not propagate")

        hooks.on(EventType.AGENT_END, on_end)

        llm = MockLLM([LLMResponse(content="normal result", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hooks=hooks)
        result = await agent.run("Q")
        assert result == "normal result"

    @pytest.mark.asyncio
    async def test_hook_abort_in_tool_after_is_swallowed(self):
        hooks = HookRegistry()

        async def on_tool_after(ctx: ToolAfterContext):
            raise HookAbort("should not propagate")

        hooks.on(EventType.TOOL_AFTER, on_tool_after)

        llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="done", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
        result = await agent.run("calc")
        assert "done" in result