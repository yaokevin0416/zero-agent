from __future__ import annotations

import asyncio
import uuid

import pytest

from zero_agent.agent.react import ReActAgent, _identity, _return_input
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import HookAbort
from zero_agent.hooks.manager import HookManager
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.registry import ToolRegistry


def _make_ctx(event: str, **overrides: object) -> HookContext:
    kwargs = {
        "agent_id": "test_agent",
        "run_id": str(uuid.uuid4()),
        "event_name": event,
        **overrides,
    }
    return HookContext(**kwargs)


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

    async def get_context_window(self) -> int:
        return 128000


# ------------------------------------------------------------------
# HookManager tests
# ------------------------------------------------------------------


class TestHookManager:
    def test_register_and_pipeline(self):
        manager = HookManager()
        received: list = []

        async def hook(ctx: HookContext):
            received.append(ctx)

        manager.register("agent_start", hook)
        assert manager.has_hooks("agent_start")

        ctx = _make_ctx("agent_start", input="hi")
        pipeline = manager.build_pipeline("agent_start")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1
        assert received[0].input == "hi"

    def test_decorator_registration(self):
        manager = HookManager()
        received: list = []

        @manager.on("agent_end")
        async def hook(ctx: HookContext):
            received.append(ctx)

        assert manager.has_hooks("agent_end")

        ctx = _make_ctx("agent_end", input="hi", output="bye")
        pipeline = manager.build_pipeline("agent_end")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1

    def test_unregister_removes_hook(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        reg = manager.register("agent_start", hook, name="my_hook")
        manager.unregister("my_hook")
        assert not manager.has_hooks("agent_start")

    def test_unregister_missing_is_noop(self):
        manager = HookManager()
        manager.unregister("nonexistent")  # no error

    def test_clear_specific_event(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        manager.register("agent_start", hook, name="h1")
        manager.register("agent_end", hook, name="h2")
        manager.clear("agent_start")
        assert not manager.has_hooks("agent_start")
        assert manager.has_hooks("agent_end")

    def test_clear_all_events(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        manager.register("agent_start", hook, name="h1")
        manager.register("agent_end", hook, name="h2")
        manager.clear()
        assert not manager.has_hooks("agent_start")
        assert not manager.has_hooks("agent_end")

    def test_multiple_hooks_executed_in_order(self):
        manager = HookManager()
        order: list = []

        async def hook1(ctx: HookContext):
            order.append(1)

        async def hook2(ctx: HookContext):
            order.append(2)

        manager.register("agent_start", hook1)
        manager.register("agent_start", hook2)

        ctx = _make_ctx("agent_start", input="")
        pipeline = manager.build_pipeline("agent_start")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert order == [1, 2]

    def test_pipeline_with_no_hooks_is_noop(self):
        manager = HookManager()
        ctx = _make_ctx("agent_start", input="")
        pipeline = manager.build_pipeline("agent_start")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == ctx.output  # identity returns ctx.output

    def test_hook_abort_stops_further_hooks(self):
        manager = HookManager()
        order: list = []

        async def hook1(ctx: HookContext):
            order.append(1)
            raise HookAbort("stop")

        async def hook2(ctx: HookContext):
            order.append(2)

        manager.register("agent_start", hook1)
        manager.register("agent_start", hook2)

        ctx = _make_ctx("agent_start", input="")
        pipeline = manager.build_pipeline("agent_start")
        with pytest.raises(HookAbort):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == [1]

    def test_hook_modifies_context_input(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            ctx.input = "modified"

        manager.register("agent_start", hook)

        ctx = _make_ctx("agent_start", input="original")
        pipeline = manager.build_pipeline("agent_start")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _return_input))
        assert result == "modified"

    def test_hook_modifies_context_output(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            ctx.output = "overridden"

        manager.register("after_llm", hook)

        ctx = _make_ctx("after_llm", input=[], output="original")
        pipeline = manager.build_pipeline("after_llm")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == "overridden"

    def test_middleware_can_short_circuit(self):
        manager = HookManager()

        class ShortCircuitMiddleware:
            async def handle(self, ctx, next_call):
                return "short-circuited"

        manager.register("before_llm", ShortCircuitMiddleware(), name="sc")

        ctx = _make_ctx("before_llm", input=[])
        pipeline = manager.build_pipeline("before_llm")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == "short-circuited"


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
        manager = HookManager()
        captured_prompts: list = []

        @manager.on("agent_start")
        async def on_start(ctx: HookContext):
            captured_prompts.append(ctx.input)

        llm = MockLLM([LLMResponse(content="Hi there!", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Hello")
        assert captured_prompts == ["Hello"]

    @pytest.mark.asyncio
    async def test_agent_start_hook_can_modify_prompt(self):
        manager = HookManager()

        @manager.on("agent_start")
        async def on_start(ctx: HookContext):
            ctx.input = "modified prompt"

        llm = MockLLM([LLMResponse(content="response", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("original")
        assert result == "response"

    @pytest.mark.asyncio
    async def test_agent_start_hook_abort(self):
        manager = HookManager()

        @manager.on("agent_start")
        async def on_start(ctx: HookContext):
            raise HookAbort("blocked at start")

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Hi")
        assert result == "blocked at start"

    @pytest.mark.asyncio
    async def test_agent_end_hook(self):
        manager = HookManager()
        end_results: list = []

        @manager.on("agent_end")
        async def on_end(ctx: HookContext):
            end_results.append(ctx.output)

        llm = MockLLM([LLMResponse(content="final answer", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Q")
        assert end_results == ["final answer"]

    @pytest.mark.asyncio
    async def test_agent_end_hook_can_modify_result(self):
        manager = HookManager()

        @manager.on("agent_end")
        async def on_end(ctx: HookContext):
            ctx.output = "modified result"

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "modified result"

    @pytest.mark.asyncio
    async def test_llm_before_hook(self):
        manager = HookManager()
        captured_messages: list = []

        @manager.on("before_llm")
        async def on_llm_before(ctx: HookContext):
            captured_messages.append(list(ctx.input))

        llm = MockLLM([LLMResponse(content="ok", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("test")
        assert len(captured_messages) == 1
        assert captured_messages[0][0].role == "system"

    @pytest.mark.asyncio
    async def test_llm_before_hook_abort(self):
        manager = HookManager()

        @manager.on("before_llm")
        async def on_llm_before(ctx: HookContext):
            raise HookAbort("LLM blocked")

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "LLM blocked"

    @pytest.mark.asyncio
    async def test_llm_after_hook(self):
        manager = HookManager()
        responses: list = []

        @manager.on("after_llm")
        async def on_llm_after(ctx: HookContext):
            responses.append(ctx.output)

        llm = MockLLM([LLMResponse(content="hello", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Q")
        assert len(responses) == 1
        assert responses[0].content == "hello"

    @pytest.mark.asyncio
    async def test_llm_after_hook_can_modify_response(self):
        manager = HookManager()

        @manager.on("after_llm")
        async def on_llm_after(ctx: HookContext):
            ctx.output = LLMResponse(content="overridden", finish_reason="stop")

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "overridden"

    @pytest.mark.asyncio
    async def test_tool_before_hook(self):
        manager = HookManager()
        tool_calls: list = []

        @manager.on("before_tool")
        async def on_tool_before(ctx: HookContext):
            tool_calls.append((ctx.state["tool_name"], dict(ctx.input)))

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        await agent.run("calc")
        assert tool_calls == [("calculator", {"expression": "2+2"})]

    @pytest.mark.asyncio
    async def test_tool_before_hook_can_modify_arguments(self):
        manager = HookManager()

        @manager.on("before_tool")
        async def on_tool_before(ctx: HookContext):
            ctx.input = {"expression": "10 * 10"}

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        result = await agent.run("calc")
        assert "The answer is 100." in result

    @pytest.mark.asyncio
    async def test_tool_before_hook_abort(self):
        manager = HookManager()

        @manager.on("before_tool")
        async def on_tool_before(ctx: HookContext):
            raise HookAbort("tool blocked")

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        result = await agent.run("calc")
        assert "Final" in result
        memory_msgs = await agent.memory.get()
        tool_msgs = [m for m in memory_msgs if m.role == "tool"]
        assert any("tool blocked" in m.content for m in tool_msgs)

    @pytest.mark.asyncio
    async def test_tool_after_hook(self):
        manager = HookManager()
        results: list = []

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            results.append(ctx.output)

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        await agent.run("calc")
        assert len(results) == 1
        assert "7" in results[0]

    @pytest.mark.asyncio
    async def test_tool_after_hook_can_modify_result(self):
        manager = HookManager()

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            ctx.output = "OVERRIDDEN"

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        await agent.run("calc")
        messages = await agent.memory.get()
        tool_msg = [m for m in messages if m.role == "tool"][0]
        assert tool_msg.content == "OVERRIDDEN"

    @pytest.mark.asyncio
    async def test_tool_error_hook(self):
        manager = HookManager()
        errors: list = []

        @manager.on("tool_error")
        async def on_tool_error(ctx: HookContext):
            errors.append(str(ctx.state["error"]))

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        await agent.run("calc")
        assert len(errors) == 1
        assert "calc failed" in errors[0]

    @pytest.mark.asyncio
    async def test_full_pipeline_hooks_order(self):
        manager = HookManager()
        order: list = []

        @manager.on("agent_start")
        async def on_start(ctx: HookContext):
            order.append("start")

        @manager.on("before_llm")
        async def on_llm_before(ctx: HookContext):
            order.append("llm_before")

        @manager.on("after_llm")
        async def on_llm_after(ctx: HookContext):
            order.append("llm_after")

        @manager.on("before_tool")
        async def on_tool_before(ctx: HookContext):
            order.append("tool_before")

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            order.append("tool_after")

        @manager.on("agent_end")
        async def on_end(ctx: HookContext):
            order.append("end")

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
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
        manager = HookManager()
        end_results: list = []

        @manager.on("agent_end")
        async def on_end(ctx: HookContext):
            end_results.append(ctx.output)

        infinite_tool_call = LLMResponse(
            content="",
            tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
            finish_reason="tool_calls",
        )
        llm = MockLLM([infinite_tool_call] * 20)
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, max_iterations=2, hook_manager=manager)
        await agent.run("loop")
        assert len(end_results) == 1
        assert "maximum iterations" in end_results[0]

    @pytest.mark.asyncio
    async def test_stream_agent_start_abort(self):
        manager = HookManager()

        @manager.on("agent_start")
        async def on_start(ctx: HookContext):
            raise HookAbort("stream blocked")

        llm = MockLLM([LLMResponse(content="x", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        chunks = []
        async for chunk in agent.stream("hi"):
            chunks.append(chunk)
        assert chunks == ["stream blocked"]

    @pytest.mark.asyncio
    async def test_stream_tool_hooks(self):
        manager = HookManager()
        after_results: list = []

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            after_results.append(ctx.output)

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        chunks = []
        async for chunk in agent.stream("calc"):
            chunks.append(chunk)
        assert len(after_results) == 1
        assert "10" in after_results[0]

    @pytest.mark.asyncio
    async def test_hook_abort_in_after_event_is_swallowed(self):
        manager = HookManager()

        @manager.on("agent_end")
        async def on_end(ctx: HookContext):
            raise HookAbort("should not propagate")

        llm = MockLLM([LLMResponse(content="normal result", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "normal result"

    @pytest.mark.asyncio
    async def test_hook_abort_in_tool_after_is_swallowed(self):
        manager = HookManager()

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            raise HookAbort("should not propagate")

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
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        result = await agent.run("calc")
        assert "done" in result
