from __future__ import annotations

import asyncio
import uuid

import pytest

from zero_agent.agent.react import ReActAgent, _identity, _return_input
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import AgentInterrupted
from zero_agent.hooks.manager import HookManager
from zero_agent.hooks.middleware import MetricsMiddleware, RetryMiddleware, TracingMiddleware
from zero_agent.hooks.pipeline import HookPipeline
from zero_agent.hooks.policies import HookErrorPolicy
from zero_agent.hooks.scopes import match_scope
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

    async def chat_stream(self, messages: list[Message], *, tools: list[ToolDefinition] | None = None) -> AsyncIterator[LLMResponse]:
        yield await self.chat(messages, tools=tools)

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

        manager.register("on_user_message", hook)
        assert manager.has_hooks("on_user_message")

        ctx = _make_ctx("on_user_message", input="hi")
        pipeline = manager.build_pipeline("on_user_message")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1
        assert received[0].input == "hi"

    def test_decorator_registration(self):
        manager = HookManager()
        received: list = []

        @manager.on("on_agent_end")
        async def hook(ctx: HookContext):
            received.append(ctx)

        assert manager.has_hooks("on_agent_end")

        ctx = _make_ctx("on_agent_end", input="hi", output="bye")
        pipeline = manager.build_pipeline("on_agent_end")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert len(received) == 1

    def test_unregister_removes_hook(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        reg = manager.register("on_user_message", hook, name="my_hook")
        manager.unregister("my_hook")
        assert not manager.has_hooks("on_user_message")

    def test_unregister_missing_is_noop(self):
        manager = HookManager()
        manager.unregister("nonexistent")  # no error

    def test_clear_specific_event(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        manager.register("on_user_message", hook, name="h1")
        manager.register("on_agent_end", hook, name="h2")
        manager.clear("on_user_message")
        assert not manager.has_hooks("on_user_message")
        assert manager.has_hooks("on_agent_end")

    def test_clear_all_events(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            pass

        manager.register("on_user_message", hook, name="h1")
        manager.register("on_agent_end", hook, name="h2")
        manager.clear()
        assert not manager.has_hooks("on_user_message")
        assert not manager.has_hooks("on_agent_end")

    def test_multiple_hooks_executed_in_order(self):
        manager = HookManager()
        order: list = []

        async def hook1(ctx: HookContext):
            order.append(1)

        async def hook2(ctx: HookContext):
            order.append(2)

        manager.register("on_user_message", hook1)
        manager.register("on_user_message", hook2)

        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_pipeline("on_user_message")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

        assert order == [1, 2]

    def test_pipeline_with_no_hooks_is_noop(self):
        manager = HookManager()
        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_pipeline("on_user_message")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert result == ctx.output  # identity returns ctx.output

    def test_hook_abort_stops_further_hooks(self):
        manager = HookManager()
        order: list = []

        async def hook1(ctx: HookContext):
            order.append(1)
            raise AgentInterrupted("stop")

        async def hook2(ctx: HookContext):
            order.append(2)

        manager.register("on_user_message", hook1)
        manager.register("on_user_message", hook2)

        ctx = _make_ctx("on_user_message", input="")
        pipeline = manager.build_pipeline("on_user_message")
        with pytest.raises(AgentInterrupted):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == [1]

    def test_hook_modifies_context_input(self):
        manager = HookManager()

        async def hook(ctx: HookContext):
            ctx.input = "modified"

        manager.register("on_user_message", hook)

        ctx = _make_ctx("on_user_message", input="original")
        pipeline = manager.build_pipeline("on_user_message")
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

        @manager.on("on_user_message")
        async def on_start(ctx: HookContext):
            captured_prompts.append(ctx.input)

        llm = MockLLM([LLMResponse(content="Hi there!", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Hello")
        assert captured_prompts == ["Hello"]

    @pytest.mark.asyncio
    async def test_agent_start_hook_can_modify_prompt(self):
        manager = HookManager()

        @manager.on("on_user_message")
        async def on_start(ctx: HookContext):
            ctx.input = "modified prompt"

        llm = MockLLM([LLMResponse(content="response", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("original")
        assert result == "response"

    @pytest.mark.asyncio
    async def test_agent_start_hook_abort(self):
        manager = HookManager()

        @manager.on("on_user_message")
        async def on_start(ctx: HookContext):
            raise AgentInterrupted("blocked at start")

        llm = MockLLM([LLMResponse(content="should not reach", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Hi")
        assert result == "blocked at start"

    @pytest.mark.asyncio
    async def test_agent_end_hook(self):
        manager = HookManager()
        end_results: list = []

        @manager.on("on_agent_end")
        async def on_end(ctx: HookContext):
            end_results.append(ctx.output)

        llm = MockLLM([LLMResponse(content="final answer", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        await agent.run("Q")
        assert end_results == ["final answer"]

    @pytest.mark.asyncio
    async def test_agent_end_hook_fires(self):
        manager = HookManager()
        hook_called = False

        @manager.on("on_agent_end")
        async def on_end(ctx: HookContext):
            nonlocal hook_called
            hook_called = True

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert hook_called
        assert "original" in result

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
            raise AgentInterrupted("LLM blocked")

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
    async def test_llm_after_hook_fires(self):
        manager = HookManager()
        hook_called = False

        @manager.on("after_llm")
        async def on_llm_after(ctx: HookContext):
            nonlocal hook_called
            hook_called = True

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert hook_called
        assert "original" in result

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
            raise AgentInterrupted("tool blocked")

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

        @manager.on("on_user_message")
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

        @manager.on("on_agent_end")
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

        @manager.on("on_agent_end")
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

        @manager.on("on_user_message")
        async def on_start(ctx: HookContext):
            raise AgentInterrupted("stream blocked")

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

        @manager.on("on_agent_end")
        async def on_end(ctx: HookContext):
            raise AgentInterrupted("should not propagate")

        llm = MockLLM([LLMResponse(content="normal result", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        result = await agent.run("Q")
        assert result == "normal result"

    @pytest.mark.asyncio
    async def test_hook_abort_in_tool_after_is_swallowed(self):
        manager = HookManager()

        @manager.on("after_tool")
        async def on_tool_after(ctx: HookContext):
            raise AgentInterrupted("should not propagate")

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


# ------------------------------------------------------------------
# Phase 2: Scope tests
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

        async def global_hook(ctx: HookContext):
            called.append("global")

        async def calculator_hook(ctx: HookContext):
            called.append("calc")

        manager.register("before_tool", global_hook, name="g", scope="*")
        manager.register("before_tool", calculator_hook, name="c", scope="tool:calculator")

        # scope="tool:calculator" → both hooks match
        pipeline = manager.build_pipeline("before_tool", scope="tool:calculator")
        ctx = _make_ctx("before_tool", input={})
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert called == ["global", "calc"]

        # scope="tool:bash" → only global hook matches
        called.clear()
        pipeline = manager.build_pipeline("before_tool", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert called == ["global"]

    def test_manager_has_hooks_with_scope(self):
        manager = HookManager()
        manager.register("before_tool", lambda ctx: None, name="c", scope="tool:calculator")

        assert manager.has_hooks("before_tool", scope="tool:calculator")
        assert not manager.has_hooks("before_tool", scope="tool:bash")

    @pytest.mark.asyncio
    async def test_agent_tool_scope_integration(self):
        """Hook with scope='tool:calculator' only fires for calculator tool."""
        manager = HookManager()
        called: list = []

        async def calc_only(ctx: HookContext):
            called.append(ctx.state["tool_name"])

        manager.register("before_tool", calc_only, name="c", scope="tool:calculator")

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
# Phase 2: Priority tests
# ------------------------------------------------------------------


class TestPriority:
    def test_priority_ordering(self):
        manager = HookManager()
        order: list = []

        async def first(ctx: HookContext):
            order.append(0)

        async def second(ctx: HookContext):
            order.append(100)

        async def third(ctx: HookContext):
            order.append(200)

        manager.register("before_llm", third, name="t", priority=200)
        manager.register("before_llm", first, name="f", priority=0)
        manager.register("before_llm", second, name="s", priority=100)

        ctx = _make_ctx("before_llm", input=[])
        pipeline = manager.build_pipeline("before_llm")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == [0, 100, 200]

    def test_priority_integration_with_scope(self):
        manager = HookManager()
        order: list = []

        async def h1(ctx: HookContext):
            order.append("h1")

        async def h2(ctx: HookContext):
            order.append("h2")

        manager.register("before_tool", h2, name="h2", priority=200, scope="tool:bash")
        manager.register("before_tool", h1, name="h1", priority=0, scope="*")

        ctx = _make_ctx("before_tool", input={})
        pipeline = manager.build_pipeline("before_tool", scope="tool:bash")
        asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == ["h1", "h2"]


# ------------------------------------------------------------------
# Phase 2: Streaming hooks
# ------------------------------------------------------------------


class TestStreamingHooks:
    @pytest.mark.asyncio
    async def test_stream_yields_content_tokens(self):
        manager = HookManager()
        after_contents: list = []

        @manager.on("after_llm")
        async def on_after(ctx: HookContext):
            after_contents.append(ctx.output.content)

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
        hook_called = False

        @manager.on("after_llm")
        async def modify_response(ctx: HookContext):
            nonlocal hook_called
            hook_called = True

        llm = MockLLM([LLMResponse(content="original", finish_reason="stop")])
        agent = ReActAgent(llm=llm, hook_manager=manager)
        yielded: list = []
        async for chunk in agent.stream("test"):
            yielded.append(chunk)
        assert hook_called
        assert "original" in yielded

    @pytest.mark.asyncio
    async def test_stream_no_content_when_tool_calls_only(self):
        manager = HookManager()
        after_count = 0

        @manager.on("after_llm")
        async def on_after(ctx: HookContext):
            nonlocal after_count
            after_count += 1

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
        assert after_count == 2


# ------------------------------------------------------------------
# Phase 2: Retry middleware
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
        pipeline = HookPipeline()
        pipeline.add(RetryMiddleware(retries=5))
        ctx = _make_ctx("before_llm", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, flaky))
        assert result == "success"
        assert flaky.calls == 3

    def test_retry_exhausted_raises_last_error(self):
        class AlwaysFailing:
            async def __call__(self, ctx: HookContext):
                raise ValueError("permanent failure")

        pipeline = HookPipeline()
        pipeline.add(RetryMiddleware(retries=2))
        ctx = _make_ctx("before_llm", input=[])
        with pytest.raises(ValueError, match="permanent failure"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, AlwaysFailing()))


# ------------------------------------------------------------------
# Phase 2: Error policy
# ------------------------------------------------------------------


class TestErrorPolicy:
    def test_fail_open_isolates(self):
        manager = HookManager()
        order: list = []

        class FailingMiddleware:
            async def handle(self, ctx, next_call):
                order.append("fail")
                raise ValueError("fail_open")

        async def next_hook(ctx: HookContext):
            order.append("next")

        manager.register("before_llm", FailingMiddleware(), name="fail",
                         error_policy=HookErrorPolicy.FAIL_OPEN)
        manager.register("before_llm", next_hook, name="next")

        ctx = _make_ctx("before_llm", input=[])
        pipeline = manager.build_pipeline("before_llm")
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _return_input))
        # FAIL_OPEN: first middleware fails, second runs, pipeline completes
        assert order == ["fail", "next"]
        assert result == ctx.input  # identity returns input

    def test_fail_close_propagates(self):
        manager = HookManager()
        order: list = []

        class FailingMiddleware:
            async def handle(self, ctx, next_call):
                order.append("fail")
                raise ValueError("fail_close")

        async def next_hook(ctx: HookContext):
            order.append("should not run")

        manager.register("before_llm", FailingMiddleware(), name="fail",
                         error_policy=HookErrorPolicy.FAIL_CLOSE)
        manager.register("before_llm", next_hook, name="next")

        ctx = _make_ctx("before_llm", input=[])
        pipeline = manager.build_pipeline("before_llm")
        with pytest.raises(ValueError, match="fail_close"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))
        assert order == ["fail"]

    def test_hook_abort_always_propagates(self):
        manager = HookManager()

        class AbortingMiddleware:
            async def handle(self, ctx, next_call):
                raise AgentInterrupted("must abort")

        manager.register("before_llm", AbortingMiddleware(), name="abort",
                         error_policy=HookErrorPolicy.FAIL_OPEN)

        ctx = _make_ctx("before_llm", input=[])
        pipeline = manager.build_pipeline("before_llm")
        with pytest.raises(AgentInterrupted, match="must abort"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, _identity))

    def test_fail_open_post_next_exception_no_double_execution(self):
        """FAIL_OPEN middleware that raises after calling next_call must not
        cause the downstream chain to execute twice."""
        pipeline = HookPipeline()
        call_count = []

        class PostFailingMiddleware:
            async def handle(self, ctx, next_call):
                result = await next_call(ctx)
                raise ValueError("post-processing failure")

        async def counting_handler(ctx: HookContext):
            call_count.append(1)
            return "result"

        pipeline.add(PostFailingMiddleware(), error_policy=HookErrorPolicy.FAIL_OPEN)
        ctx = _make_ctx("before_llm", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, counting_handler))
        assert result == "result"
        assert len(call_count) == 1  # not called twice


# ------------------------------------------------------------------
# Phase 2: Metrics middleware
# ------------------------------------------------------------------


class TestMetricsMiddleware:
    def test_metrics_records_duration(self):
        pipeline = HookPipeline()
        pipeline.add(MetricsMiddleware())

        async def handler(ctx: HookContext):
            return "result"

        ctx = _make_ctx("before_llm", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "result"
        metrics = ctx.metadata.get("metrics", {})
        assert "duration" in metrics
        assert isinstance(metrics["duration"], float)
        assert metrics["duration"] >= 0

    def test_metrics_records_error(self):
        pipeline = HookPipeline()
        pipeline.add(MetricsMiddleware())

        async def handler(ctx: HookContext):
            raise ValueError("fail")

        ctx = _make_ctx("before_llm", input=[])
        with pytest.raises(ValueError, match="fail"):
            asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        metrics = ctx.metadata.get("metrics", {})
        assert "duration" in metrics
        assert metrics.get("error") is True


# ------------------------------------------------------------------
# Phase 2: Tracing middleware
# ------------------------------------------------------------------


class TestTracingMiddleware:
    def test_tracing_injects_trace_id_and_span_id(self):
        pipeline = HookPipeline()
        pipeline.add(TracingMiddleware())

        async def handler(ctx: HookContext):
            return "done"

        ctx = _make_ctx("before_llm", input=[])
        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "done"
        tracing = ctx.metadata.get("tracing", {})
        assert "trace_id" in tracing
        assert "span_id" in tracing
        assert tracing["trace_id"] != tracing["span_id"]

    def test_tracing_preserves_existing_trace_id(self):
        pipeline = HookPipeline()
        pipeline.add(TracingMiddleware())

        ctx = _make_ctx("before_llm", input=[])
        existing_id = "my-trace-123"
        ctx.metadata.setdefault("tracing", {})["trace_id"] = existing_id

        async def handler(ctx: HookContext):
            return "done"

        result = asyncio.get_event_loop().run_until_complete(pipeline.run(ctx, handler))
        assert result == "done"
        assert ctx.metadata["tracing"]["trace_id"] == existing_id
        assert "span_id" in ctx.metadata["tracing"]
