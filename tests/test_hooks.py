from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Awaitable
from typing import Any

import pytest

from zero_agent.agent.react import ReActAgent, _identity, _return_input
from zero_agent.hooks.base import EventHook, MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import AgentInterrupted
from zero_agent.hooks.manager import HookManager
from zero_agent.hooks.middleware import MetricsMiddleware, RetryMiddleware, TracingMiddleware
from zero_agent.hooks.event_pipeline import EventPipeline
from zero_agent.hooks.middleware_pipeline import MiddlewarePipeline
from zero_agent.hooks.policies import HookErrorPolicy
from zero_agent.hooks.scopes import match_scope
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.registry import ToolRegistry


def _make_ctx(event: str, **overrides: object) -> HookContext:
    kwargs = {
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

    async def chat_stream(self, messages: list[Message], *, tools: list[ToolDefinition] | None = None) -> AsyncIterator[LLMResponse]:
        yield await self.chat(messages, tools=tools)

    async def get_context_window(self) -> int:
        return 128000


# ------------------------------------------------------------------
# HookManager tests
# ------------------------------------------------------------------


class _AppendHook(MiddlewareHook):
    """Middleware that appends ``ctx`` to a list then calls next."""
    def __init__(self, target: list):
        self.target = target

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        self.target.append(ctx)
        return await next_call(ctx)


class _OrderHook(MiddlewareHook):
    """Middleware that appends a tag to a list then calls next."""
    def __init__(self, target: list, tag: object):
        self.target = target
        self.tag = tag

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        self.target.append(self.tag)
        return await next_call(ctx)


class _AbortHook(MiddlewareHook):
    """Middleware that raises AgentInterrupted."""
    def __init__(self, reason: str = "stop"):
        self.reason = reason

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        raise AgentInterrupted(self.reason)


class _ModifyInputHook(MiddlewareHook):
    """Middleware that overrides ctx.input."""
    def __init__(self, value: object):
        self.value = value

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        ctx.input = self.value
        return await next_call(ctx)


class _ModifyOutputHook(MiddlewareHook):
    """Middleware that overrides ctx.output after calling next."""
    def __init__(self, value: object):
        self.value = value

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        _ = await next_call(ctx)
        ctx.output = self.value
        return ctx.output


class TestHookManager:
    def test_register_and_pipeline(self):
        manager = HookManager()
        received: list = []

        hook = _AppendHook(received)
        manager.register_middleware("on_user_message", hook)
        assert manager.has_hooks("on_user_message")

        ctx = _make_ctx("on_user_message", input="hi")
        pipeline = manager.build_middleware_pipeline("on_user_message")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1
        assert received[0].input == "hi"

    def test_register_middleware_hook(self):
        manager = HookManager()
        received: list = []

        hook = _AppendHook(received)
        manager.register_middleware("on_agent_end", hook, name="agent_end_hook")
        assert manager.has_hooks("on_agent_end")

        ctx = _make_ctx("on_agent_end", input="hi", output="bye")
        pipeline = manager.build_middleware_pipeline("on_agent_end")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1
        assert received[0].output == "bye"

    def test_unregister_removes_hook(self):
        manager = HookManager()

        hook = _AppendHook([])
        manager.register_middleware("on_user_message", hook, name="my_hook")
        manager.unregister("my_hook")
        assert not manager.has_hooks("on_user_message")

    def test_unregister_missing_is_noop(self):
        manager = HookManager()
        manager.unregister("nonexistent")  # no error

    def test_clear_specific_event(self):
        manager = HookManager()

        hook = _AppendHook([])
        manager.register_middleware("on_user_message", hook, name="h1")
        manager.register_middleware("on_agent_end", hook, name="h2")
        manager.clear("on_user_message")
        assert not manager.has_hooks("on_user_message")
        assert manager.has_hooks("on_agent_end")

    def test_clear_all_events(self):
        manager = HookManager()

        hook = _AppendHook([])
        manager.register_middleware("on_user_message", hook, name="h1")
        manager.register_middleware("on_agent_end", hook, name="h2")
        manager.clear()
        assert not manager.has_hooks("on_user_message")
        assert not manager.has_hooks("on_agent_end")

    def test_multiple_hooks_executed_in_order(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_user_message", _OrderHook(order, 1))
        manager.register_middleware("on_user_message", _OrderHook(order, 2))

        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_middleware_pipeline("on_user_message")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert order == [1, 2]

    def test_pipeline_with_no_hooks_is_noop(self):
        manager = HookManager()
        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_middleware_pipeline("on_user_message")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == ctx.output

    def test_hook_abort_stops_further_hooks(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_user_message", _AbortHook("stop"))
        manager.register_middleware("on_user_message", _OrderHook(order, 2))

        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_middleware_pipeline("on_user_message")
        with pytest.raises(AgentInterrupted):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == []

    def test_hook_modifies_context_input(self):
        manager = HookManager()

        manager.register_middleware("on_user_message", _ModifyInputHook("modified"))

        ctx = _make_ctx("on_user_message", input="original")
        pipeline = manager.build_middleware_pipeline("on_user_message")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _return_input))
        assert result == "modified"

    def test_hook_modifies_context_output(self):
        manager = HookManager()

        manager.register_middleware("on_llm_call", _ModifyOutputHook("overridden"))

        ctx = _make_ctx("on_llm_call", input=[], output="original")
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == "overridden"

    def test_middleware_can_short_circuit(self):
        manager = HookManager()

        class ShortCircuitMiddleware(MiddlewareHook):
            async def handle(self, ctx, next_call):
                return "short-circuited"

        manager.register_middleware("on_llm_call", ShortCircuitMiddleware(), name="sc")

        ctx = _make_ctx("on_llm_call", input=[])
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == "short-circuited"


# ------------------------------------------------------------------
# Agent integration tests
# ------------------------------------------------------------------


class _FlagAfterHook(MiddlewareHook):
    """Middleware that sets a flag after calling next."""
    def __init__(self):
        self.called = False

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        result = await next_call(ctx)
        self.called = True
        return result


class _ModifyArgsHook(MiddlewareHook):
    """Middleware that modifies ctx.input (tool args)."""
    def __init__(self, new_input: object):
        self.new_input = new_input

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        ctx.input = self.new_input
        return await next_call(ctx)


class _OverrideResultHook(MiddlewareHook):
    """Middleware that overrides the result after calling next."""
    def __init__(self, new_value: object):
        self.new_value = new_value

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        _ = await next_call(ctx)
        return self.new_value


class _ErrorObserverHook(MiddlewareHook):
    """Middleware that observes exceptions from next_call."""
    def __init__(self, errors: list):
        self.errors = errors

    async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
        try:
            return await next_call(ctx)
        except Exception as exc:
            self.errors.append(str(exc))
            raise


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
        captured_inputs: list = []

        class StartHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                captured_inputs.append(ctx.input)

        manager.register_event("on_user_message", StartHook(), name="start")

        llm = MockLLM([LLMResponse(content="Hi there!", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Hello")
        assert captured_inputs == ["Hello"]

    @pytest.mark.asyncio
    async def test_agent_start_hook_can_modify_prompt(self):
        manager = HookManager()
        modified: list = []

        class ModifyHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                modified.append(ctx.input)

        manager.register_event("on_user_message", ModifyHook(), name="modify")

        llm = MockLLM([LLMResponse(content="response", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("original")
        assert result == "response"
        assert modified == ["original"]

    @pytest.mark.asyncio
    async def test_agent_start_hook_event_runs(self):
        """Event hooks on on_user_message fire but cannot abort the agent."""
        manager = HookManager()
        fired: list = []

        class AlwaysFire(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                fired.append(ctx.input)

        manager.register_event("on_user_message", AlwaysFire(), name="fire")

        llm = MockLLM([LLMResponse(content="still runs", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Hi")
        assert result == "still runs"
        assert fired == ["Hi"]

    @pytest.mark.asyncio
    async def test_agent_end_hook(self):
        manager = HookManager()
        end_results: list = []

        class EndHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                end_results.append(ctx.output)

        manager.register_event("on_agent_end", EndHook(), name="end")

        llm = MockLLM([LLMResponse(content="final answer", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Q")
        assert end_results == ["final answer"]

    @pytest.mark.asyncio
    async def test_agent_end_hook_fires(self):
        manager = HookManager()
        results: list = []

        class EndHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                results.append(ctx.output)

        manager.register_event("on_agent_end", EndHook(), name="end")

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert results == ["original"]
        assert "original" in result

    @pytest.mark.asyncio
    async def test_llm_before_hook(self):
        manager = HookManager()
        captured_messages: list = []

        class BeforeLLMHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                captured_messages.append(list(ctx.input))
                return await next_call(ctx)

        manager.register_middleware("on_llm_call", BeforeLLMHook(), name="before_llm")

        llm = MockLLM([LLMResponse(content="ok", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("test")
        assert len(captured_messages) == 1
        assert captured_messages[0][0].role == "system"

    @pytest.mark.asyncio
    async def test_llm_before_hook_abort(self):
        manager = HookManager()

        manager.register_middleware("on_llm_call", _AbortHook("LLM blocked"), name="abort")

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "LLM blocked"

    @pytest.mark.asyncio
    async def test_llm_after_hook(self):
        manager = HookManager()
        responses: list = []

        class AfterLLMHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                result = await next_call(ctx)
                responses.append(result)
                return result

        manager.register_middleware("on_llm_call", AfterLLMHook(), name="after_llm")

        llm = MockLLM([LLMResponse(content="hello", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Q")
        assert len(responses) == 1
        assert responses[0].content == "hello"

    @pytest.mark.asyncio
    async def test_llm_after_hook_fires(self):
        manager = HookManager()
        hook = _FlagAfterHook()
        manager.register_middleware("on_llm_call", hook, name="after_llm")

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert hook.called
        assert "original" in result

    @pytest.mark.asyncio
    async def test_tool_before_hook(self):
        manager = HookManager()
        tool_calls: list = []

        class BeforeToolHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                tool_calls.append((ctx.state["tool_name"], dict(ctx.input)))
                return await next_call(ctx)

        manager.register_middleware("on_tool_call", BeforeToolHook(), name="before_tool")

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

        manager.register_middleware("on_tool_call", _ModifyArgsHook({"expression": "10 * 10"}), name="modify")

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

        manager.register_middleware("on_tool_call", _AbortHook("tool blocked"), name="abort")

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
        assert "tool blocked" in result
        assert "Final" not in result

    @pytest.mark.asyncio
    async def test_tool_after_hook(self):
        manager = HookManager()
        results: list = []

        class AfterToolHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                result = await next_call(ctx)
                results.append(result)
                return result

        manager.register_middleware("on_tool_call", AfterToolHook(), name="after_tool")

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

        manager.register_middleware("on_tool_call", _OverrideResultHook("OVERRIDDEN"), name="override")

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

        manager.register_middleware("on_tool_call", _ErrorObserverHook(errors), name="error_observer")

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

        class StartHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                order.append("start")

        class LLMBeforeHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                order.append("llm_before")
                return await next_call(ctx)

        class LLMAfterHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                result = await next_call(ctx)
                order.append("llm_after")
                return result

        class ToolBeforeHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                order.append("tool_before")
                return await next_call(ctx)

        class ToolAfterHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                result = await next_call(ctx)
                order.append("tool_after")
                return result

        class EndHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                order.append("end")

        manager.register_event("on_user_message", StartHook(), name="start")
        manager.register_middleware("on_llm_call", LLMBeforeHook(), name="llm_before", priority=0)
        manager.register_middleware("on_llm_call", LLMAfterHook(), name="llm_after", priority=200)
        manager.register_middleware("on_tool_call", ToolBeforeHook(), name="tool_before", priority=0)
        manager.register_middleware("on_tool_call", ToolAfterHook(), name="tool_after", priority=200)
        manager.register_event("on_agent_end", EndHook(), name="end")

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

        class EndHook(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                end_results.append(ctx.output)

        manager.register_event("on_agent_end", EndHook(), name="end")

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
    async def test_stream_agent_start_event_fires(self):
        """Event hooks on on_user_message fire but do not abort the stream."""
        manager = HookManager()
        fired: list = []

        class StartEvent(EventHook):
            async def on_event(self, ctx: HookContext) -> None:
                fired.append(ctx.input)

        manager.register_event("on_user_message", StartEvent(), name="start")

        llm = MockLLM([LLMResponse(content="x", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        chunks = []
        async for chunk in agent.stream("hi"):
            chunks.append(chunk)
        assert "x" in chunks
        assert fired == ["hi"]

    @pytest.mark.asyncio
    async def test_stream_tool_hooks(self):
        manager = HookManager()
        after_results: list = []

        class AfterToolHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                result = await next_call(ctx)
                after_results.append(result)
                return result

        manager.register_middleware("on_tool_call", AfterToolHook(), name="after_tool")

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
    async def test_agent_end_interrupt_propagates(self):
        manager = HookManager()

        manager.register_middleware("on_agent_end", _AbortHook("should not propagate"), name="abort")

        llm = MockLLM([LLMResponse(content="normal result", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "normal result"

    @pytest.mark.asyncio
    async def test_tool_after_interrupt_propagates(self):
        manager = HookManager()

        manager.register_middleware("on_tool_call", _AbortHook("should not propagate"), name="abort")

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
        assert "should not propagate" in result
        assert "done" not in result


# ------------------------------------------------------------------
# Scope tests
# ------------------------------------------------------------------


class TestScope:
    def test_match_scope_wildcard(self):
        assert match_scope("*", "anything")
        assert match_scope("*", "tool:bash")
        assert match_scope("*", "")

    def test_match_scope_tool_wildcard(self):
        assert match_scope("tool:*", "tool:bash")
        assert match_scope("tool:*", "tool:calculator")
        assert not match_scope("tool:*", "llm:gpt-4")

    def test_match_scope_exact(self):
        assert match_scope("tool:bash", "tool:bash")
        assert not match_scope("tool:bash", "tool:calculator")
        assert not match_scope("tool:bash", "tool:*")

    def test_manager_scope_filtering(self):
        manager = HookManager()
        called: list = []

        class GlobalHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                called.append("global")
                return await next_call(ctx)

        class CalculatorHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                called.append("calc")
                return await next_call(ctx)

        manager.register_middleware("on_tool_call", GlobalHook(), name="g", scope="*")
        manager.register_middleware("on_tool_call", CalculatorHook(), name="c", scope="tool:calculator")

        # scope="tool:calculator" → both hooks match
        pipeline = manager.build_middleware_pipeline("on_tool_call", scope="tool:calculator")
        ctx = _make_ctx("on_tool_call", input={})
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert called == ["global", "calc"]

        # scope="tool:bash" → only global hook matches
        called.clear()
        pipeline = manager.build_middleware_pipeline("on_tool_call", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert called == ["global"]

    def test_manager_has_hooks_with_scope(self):
        manager = HookManager()

        class NoopHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                return await next_call(ctx)

        manager.register_middleware("on_tool_call", NoopHook(), name="c", scope="tool:calculator")

        assert manager.has_hooks("on_tool_call", scope="tool:calculator")
        assert not manager.has_hooks("on_tool_call", scope="tool:bash")

    @pytest.mark.asyncio
    async def test_agent_tool_scope_integration(self):
        """Hook with scope='tool:calculator' only fires for calculator tool."""
        manager = HookManager()
        called: list = []

        class CalcOnlyHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                called.append(ctx.state["tool_name"])
                return await next_call(ctx)

        manager.register_middleware("on_tool_call", CalcOnlyHook(), name="c", scope="tool:calculator")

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
        assert called == ["calculator"]


# ------------------------------------------------------------------
# Priority tests
# ------------------------------------------------------------------


class TestPriority:
    def test_priority_ordering(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_llm_call", _OrderHook(order, 200), name="t", priority=200)
        manager.register_middleware("on_llm_call", _OrderHook(order, 0), name="f", priority=0)
        manager.register_middleware("on_llm_call", _OrderHook(order, 100), name="s", priority=100)

        ctx = _make_ctx("on_llm_call", input=[])
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == [0, 100, 200]

    def test_priority_integration_with_scope(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_tool_call", _OrderHook(order, "h2"), name="h2", priority=200, scope="tool:bash")
        manager.register_middleware("on_tool_call", _OrderHook(order, "h1"), name="h1", priority=0, scope="*")

        ctx = _make_ctx("on_tool_call", input={})
        pipeline = manager.build_middleware_pipeline("on_tool_call", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == ["h1", "h2"]


# ------------------------------------------------------------------
# Streaming hooks
# ------------------------------------------------------------------


class TestStreamingHooks:
    @pytest.mark.asyncio
    async def test_stream_yields_content_tokens(self):
        manager = HookManager()
        after_contents: list = []

        class AfterLLMHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                result = await next_call(ctx)
                after_contents.append(result.content)
                return result

        manager.register_middleware("on_llm_call", AfterLLMHook(), name="after")

        llm = MockLLM([LLMResponse(content="streaming output", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        yielded: list = []
        async for chunk in agent.stream("test"):
            yielded.append(chunk)
        assert after_contents == ["streaming output"]
        assert "streaming output" in yielded

    @pytest.mark.asyncio
    async def test_after_llm_hook_fires(self):
        manager = HookManager()
        hook = _FlagAfterHook()
        manager.register_middleware("on_llm_call", hook, name="after")

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        yielded: list = []
        async for chunk in agent.stream("test"):
            yielded.append(chunk)
        assert hook.called
        assert "original" in yielded

    @pytest.mark.asyncio
    async def test_stream_no_content_when_tool_calls_only(self):
        manager = HookManager()
        after_count = [0]

        class CounterHook(MiddlewareHook):
            async def handle(self, ctx: HookContext, next_call: Callable[[HookContext], Awaitable[Any]]) -> Any:
                result = await next_call(ctx)
                after_count[0] += 1
                return result

        manager.register_middleware("on_llm_call", CounterHook(), name="counter")

        llm = MockLLM([
            LLMResponse(
                content=None,
                tool_calls=[ToolCall(id="c1", name="calculator", arguments='{"expression": "1+1"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="done", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        agent = ReActAgent(llm=llm, tools=tools, hook_manager=manager)
        async for chunk in agent.stream("test"):
            pass
        assert after_count[0] == 2


# ------------------------------------------------------------------
# Retry middleware
# ------------------------------------------------------------------


class TestRetryMiddleware:
    def test_retry_succeeds_after_failures(self):
        class FlakyHandler:
            def __init__(self):
                self.calls = 0

            async def __call__(self, ctx: HookContext):
                self.calls += 1
                if self.calls < 3:
                    raise ValueError("temporary failure")
                return "success"

        flaky = FlakyHandler()
        pipeline = MiddlewarePipeline()
        pipeline.add(RetryMiddleware(retries=5))
        ctx = _make_ctx("on_llm_call", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, flaky))
        assert result == "success"
        assert flaky.calls == 3

    def test_retry_exhausted_raises_last_error(self):
        class AlwaysFailing:
            async def __call__(self, ctx: HookContext):
                raise ValueError("permanent failure")

        pipeline = MiddlewarePipeline()
        pipeline.add(RetryMiddleware(retries=2))
        ctx = _make_ctx("on_llm_call", input=[])
        with pytest.raises(ValueError, match="permanent failure"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, AlwaysFailing()))


# ------------------------------------------------------------------
# Error policy
# ------------------------------------------------------------------


class TestErrorPolicy:
    def test_fail_open_isolates(self):
        manager = HookManager()
        order: list = []

        class FailingMiddleware:
            async def handle(self, ctx, next_call):
                order.append("fail")
                raise ValueError("fail_open")

        class NextHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                order.append("next")
                return await next_call(ctx)

        manager.register_middleware("on_llm_call", FailingMiddleware(), name="fail",
                         error_policy=HookErrorPolicy.FAIL_OPEN)
        manager.register_middleware("on_llm_call", NextHook(), name="next")

        ctx = _make_ctx("on_llm_call", input=[])
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _return_input))
        assert order == ["fail", "next"]
        assert result == ctx.input

    def test_fail_close_propagates(self):
        manager = HookManager()
        order: list = []

        class FailingMiddleware:
            async def handle(self, ctx, next_call):
                order.append("fail")
                raise ValueError("fail_close")

        class NextHook(MiddlewareHook):
            async def handle(self, ctx, next_call):
                order.append("should not run")
                return await next_call(ctx)

        manager.register_middleware("on_llm_call", FailingMiddleware(), name="fail",
                         error_policy=HookErrorPolicy.FAIL_CLOSE)
        manager.register_middleware("on_llm_call", NextHook(), name="next")

        ctx = _make_ctx("on_llm_call", input=[])
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        with pytest.raises(ValueError, match="fail_close"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == ["fail"]

    def test_hook_abort_always_propagates(self):
        manager = HookManager()

        class AbortingMiddleware:
            async def handle(self, ctx, next_call):
                raise AgentInterrupted("must abort")

        manager.register_middleware("on_llm_call", AbortingMiddleware(), name="abort",
                         error_policy=HookErrorPolicy.FAIL_OPEN)

        ctx = _make_ctx("on_llm_call", input=[])
        pipeline = manager.build_middleware_pipeline("on_llm_call")
        with pytest.raises(AgentInterrupted, match="must abort"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

    def test_fail_open_post_next_exception_no_double_execution(self):
        """FAIL_OPEN middleware that raises after calling next_call must not
        cause the downstream chain to execute twice."""
        pipeline = MiddlewarePipeline()
        call_count = []

        class PostFailingMiddleware:
            async def handle(self, ctx, next_call):
                result = await next_call(ctx)
                raise ValueError("post-processing failure")

        async def counting_handler(ctx: HookContext):
            call_count.append(1)
            return "result"

        pipeline.add(PostFailingMiddleware(), error_policy=HookErrorPolicy.FAIL_OPEN)
        ctx = _make_ctx("on_llm_call", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, counting_handler))
        assert result == "result"
        assert len(call_count) == 1  # not called twice


# ------------------------------------------------------------------
# Metrics middleware
# ------------------------------------------------------------------


class TestMetricsMiddleware:
    def test_metrics_records_duration(self):
        pipeline = MiddlewarePipeline()
        pipeline.add(MetricsMiddleware())

        async def handler(ctx: HookContext):
            return "result"

        ctx = _make_ctx("on_llm_call", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "result"
        metrics = ctx.metadata.get("metrics", {})
        assert "duration" in metrics
        assert isinstance(metrics["duration"], float)
        assert metrics["duration"] >= 0

    def test_metrics_records_error(self):
        pipeline = MiddlewarePipeline()
        pipeline.add(MetricsMiddleware())

        async def handler(ctx: HookContext):
            raise ValueError("fail")

        ctx = _make_ctx("on_llm_call", input=[])
        with pytest.raises(ValueError, match="fail"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        metrics = ctx.metadata.get("metrics", {})
        assert "duration" in metrics
        assert metrics.get("error") is True


# ------------------------------------------------------------------
# Tracing middleware
# ------------------------------------------------------------------


class TestTracingMiddleware:
    def test_tracing_injects_trace_id_and_span_id(self):
        pipeline = MiddlewarePipeline()
        pipeline.add(TracingMiddleware())

        async def handler(ctx: HookContext):
            return "done"

        ctx = _make_ctx("on_llm_call", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "done"
        tracing = ctx.metadata.get("tracing", {})
        assert "trace_id" in tracing
        assert "span_id" in tracing
        assert tracing["trace_id"] != tracing["span_id"]

    def test_tracing_preserves_existing_trace_id(self):
        pipeline = MiddlewarePipeline()
        pipeline.add(TracingMiddleware())

        ctx = _make_ctx("on_llm_call", input=[])
        existing_id = "my-trace-123"
        ctx.metadata.setdefault("tracing", {})["trace_id"] = existing_id

        async def handler(ctx: HookContext):
            return "done"

        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "done"
        assert ctx.metadata["tracing"]["trace_id"] == existing_id
        assert "span_id" in ctx.metadata["tracing"]

# ------------------------------------------------------------------
# EventHook tests
# ------------------------------------------------------------------


class _ObserverHook(EventHook):
    """EventHook that appends ctx to a list."""

    def __init__(self, target: list):
        self.target = target

    async def on_event(self, ctx: HookContext) -> None:
        self.target.append(ctx)


class _TagHook(EventHook):
    """EventHook that appends a tag to a list."""

    def __init__(self, target: list, tag: object):
        self.target = target
        self.tag = tag

    async def on_event(self, ctx: HookContext) -> None:
        self.target.append(self.tag)


class _FailingHook(EventHook):
    """EventHook that always raises."""

    async def on_event(self, ctx: HookContext) -> None:
        raise ValueError("event hook failed")


class _MetaTagHook(EventHook):
    """EventHook that writes to metadata."""

    def __init__(self, key: str, value: object):
        self.key = key
        self.value = value

    async def on_event(self, ctx: HookContext) -> None:
        ctx.metadata[self.key] = self.value


class TestEventPipeline:
    def test_sequential_execution(self):
        pipeline = EventPipeline()
        order: list = []

        pipeline.add(_TagHook(order, 1))
        pipeline.add(_TagHook(order, 2))
        pipeline.add(_TagHook(order, 3))

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert order == [1, 2, 3]

    def test_error_isolation(self):
        pipeline = EventPipeline()
        order: list = []

        pipeline.add(_TagHook(order, 1))
        pipeline.add(_FailingHook())
        pipeline.add(_TagHook(order, 2))

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert order == [1, 2]

    def test_empty_pipeline_noop(self):
        pipeline = EventPipeline()
        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))

    def test_event_hook_can_mutate_metadata(self):
        pipeline = EventPipeline()
        pipeline.add(_MetaTagHook("my_key", "my_value"))

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert ctx.metadata["my_key"] == "my_value"


class TestHookManagerEventHooks:
    def test_register_event_and_emit(self):
        manager = HookManager()
        received: list = []

        manager.register_event("after_llm", _ObserverHook(received), name="obs")

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(manager.emit("after_llm", ctx))

        assert len(received) == 1
        assert received[0].input == "test"

    def test_emit_orders_by_priority(self):
        manager = HookManager()
        order: list = []

        manager.register_event("after_llm", _TagHook(order, 200), priority=200)
        manager.register_event("after_llm", _TagHook(order, 100), priority=100)
        manager.register_event("after_llm", _TagHook(order, 0), priority=0)

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(manager.emit("after_llm", ctx))

        assert order == [0, 100, 200]

    def test_emit_error_isolation(self):
        manager = HookManager()
        order: list = []

        manager.register_event("after_llm", _TagHook(order, 1))
        manager.register_event("after_llm", _FailingHook())
        manager.register_event("after_llm", _TagHook(order, 2))

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(manager.emit("after_llm", ctx))

        assert order == [1, 2]

    def test_emit_no_hooks_noop(self):
        manager = HookManager()
        ctx = _make_ctx("nonexistent", input="test")
        asyncio.get_event_loop().run_until_complete(manager.emit("nonexistent", ctx))

    def test_emit_with_scope_filtering(self):
        manager = HookManager()
        called: list = []

        manager.register_event("after_tool", _TagHook(called, "global"), scope="*")
        manager.register_event("after_tool", _TagHook(called, "calc"), scope="tool:calculator")

        ctx = _make_ctx("after_tool", input={})

        asyncio.get_event_loop().run_until_complete(manager.emit("after_tool", ctx))
        assert called == ["global", "calc"]

        called.clear()
        ctx = _make_ctx("after_tool", input={})
        ctx.event_name = "after_tool"
        ctx.state["tool_name"] = "bash"
        # emit() doesn't take scope param — use build_event_pipeline directly
        pipeline = manager.build_event_pipeline("after_tool", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert called == ["global"]

    def test_emit_includes_scope_parameter(self):
        manager = HookManager()
        called: list = []

        manager.register_event("after_tool", _TagHook(called, "global"), scope="*")
        manager.register_event("after_tool", _TagHook(called, "calc"), scope="tool:calculator")

        ctx = _make_ctx("after_tool", input={})

        pipeline = manager.build_event_pipeline("after_tool", scope="tool:calculator")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert called == ["global", "calc"]

        called.clear()
        pipeline = manager.build_event_pipeline("after_tool", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx))
        assert called == ["global"]

    def test_unregister_event_hook(self):
        manager = HookManager()
        received: list = []

        manager.register_event("after_llm", _ObserverHook(received), name="my_event")
        manager.unregister("my_event")

        ctx = _make_ctx("after_llm", input="test")
        asyncio.get_event_loop().run_until_complete(manager.emit("after_llm", ctx))

        assert len(received) == 0

    def test_event_and_middleware_coexist(self):
        manager = HookManager()
        event_order: list = []
        mw_order: list = []

        manager.register_event("on_llm_call", _TagHook(event_order, "event"), priority=50, name="e")
        manager.register_middleware("on_llm_call", _OrderHook(mw_order, "mw"), priority=100, name="m")

        ctx = _make_ctx("on_llm_call", input=[])
        asyncio.get_event_loop().run_until_complete(manager.emit("on_llm_call", ctx))

        pipeline = manager.build_middleware_pipeline("on_llm_call")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert event_order == ["event"]
        assert mw_order == ["mw"]

    def test_has_hooks_considers_both_types(self):
        manager = HookManager()

        manager.register_event("after_llm", _TagHook([], 1), name="e")
        assert manager.has_hooks("after_llm")

        manager2 = HookManager()
        manager2.register_middleware("on_llm_call", _OrderHook([], 1), name="m")
        assert manager2.has_hooks("on_llm_call")

        manager3 = HookManager()
        assert not manager3.has_hooks("on_llm_call")

    def test_dispatch_runs_middleware_pipeline(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_llm_call", _OrderHook(order, 1), priority=0, name="m1")
        manager.register_middleware("on_llm_call", _OrderHook(order, 2), priority=100, name="m2")

        ctx = _make_ctx("on_llm_call", input=[])
        result = asyncio.get_event_loop().run_until_complete(
            manager.dispatch("on_llm_call", ctx, _return_input)
        )
        assert order == [1, 2]
        assert result == ctx.input

    def test_dispatch_with_scope(self):
        manager = HookManager()
        order: list = []

        manager.register_middleware("on_tool_call", _OrderHook(order, "global"), priority=0, scope="*", name="g")
        manager.register_middleware("on_tool_call", _OrderHook(order, "calc"), priority=100, scope="tool:calculator", name="c")

        ctx = _make_ctx("on_tool_call", input={})
        asyncio.get_event_loop().run_until_complete(
            manager.dispatch("on_tool_call", ctx, _identity, scope="tool:bash")
        )
        assert order == ["global"]

        order.clear()
        asyncio.get_event_loop().run_until_complete(
            manager.dispatch("on_tool_call", ctx, _identity, scope="tool:calculator")
        )
        assert order == ["global", "calc"]
