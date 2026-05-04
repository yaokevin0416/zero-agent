from __future__ import annotations

import pytest

from zero_agent.agent.react import ReActAgent
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.tool.builtin.calculator import CalculatorTool
from zero_agent.tool.builtin.subagent import (
    GENERAL_SUBAGENT,
    Subagent,
    SubagentRegistry,
    SubagentTool,
)
from zero_agent.tool.registry import ToolRegistry


class MockLLM(BaseLLM):
    """Deterministic mock LLM for testing the sub-agent tool."""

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


_system_prompt = "You are a sub-agent."


class TestSubagentTool:
    @pytest.mark.asyncio
    async def test_simple_subagent(self) -> None:
        """Sub-agent responds directly without tool calls."""
        llm = MockLLM([
            LLMResponse(content="Task completed.", finish_reason="stop"),
        ])
        tool = SubagentTool(llm=llm)
        result = await tool.execute(prompt="Do something")
        assert result == "Task completed."

    @pytest.mark.asyncio
    async def test_subagent_with_tools(self) -> None:
        """Sub-agent uses CalculatorTool for multi-step reasoning."""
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
            LLMResponse(content="The result is 5.", finish_reason="stop"),
        ])
        parent_tools = ToolRegistry()
        parent_tools.register(CalculatorTool())
        registry = SubagentRegistry()
        registry.register(Subagent(
            name="custom",
            description="Math subagent",
            system_prompt=_system_prompt,
            allowed_tools=["calculator"],
        ))
        subagent = SubagentTool(llm=llm, subagents=registry)
        subagent._inject_context(llm, None, parent_tools)
        result = await subagent.execute(prompt="What is 2+3?", subagent_type="custom")
        assert result == "The result is 5."

    @pytest.mark.asyncio
    async def test_subagent_max_iterations(self) -> None:
        """Sub-agent stops when exceeding max_iterations."""
        infinite_call = LLMResponse(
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
        llm = MockLLM([infinite_call] * 20)
        parent_tools = ToolRegistry()
        parent_tools.register(CalculatorTool())
        registry = SubagentRegistry()
        registry.register(Subagent(
            name="bounded",
            description="Bounded subagent",
            system_prompt=_system_prompt,
            allowed_tools=["calculator"],
            max_iterations=2,
        ))
        subagent = SubagentTool(llm=llm, subagents=registry)
        subagent._inject_context(llm, None, parent_tools)
        result = await subagent.execute(prompt="Keep calculating", subagent_type="bounded")
        assert "maximum iterations" in result

    @pytest.mark.asyncio
    async def test_subagent_memory_isolation(self) -> None:
        """Sub-agent's conversation history is discarded between calls."""
        llm = MockLLM([
            LLMResponse(content="First result.", finish_reason="stop"),
            LLMResponse(content="Second result.", finish_reason="stop"),
        ])
        subagent = SubagentTool(llm=llm)
        result1 = await subagent.execute(prompt="First task")
        result2 = await subagent.execute(prompt="Second task")
        assert result1 == "First result."
        assert result2 == "Second result."

    @pytest.mark.asyncio
    async def test_subagent_explore_type(self) -> None:
        """Explore-type sub-agent."""
        llm = MockLLM([
            LLMResponse(content="Found 3 files matching pattern.", finish_reason="stop"),
        ])
        subagent = SubagentTool(llm=llm)
        result = await subagent.execute(
            prompt="Find all Python files",
            subagent_type="explore",
        )
        assert "Found 3 files" in result

    @pytest.mark.asyncio
    async def test_subagent_tool_definition(self) -> None:
        """Verify the tool definition matches expected schema."""
        subagent = SubagentTool()
        definition = subagent.to_definition()
        assert definition["type"] == "function"
        func = definition["function"]
        assert func["name"] == "task"
        assert "prompt" in func["parameters"]["properties"]
        assert "prompt" in func["parameters"]["required"]

    @pytest.mark.asyncio
    async def test_unknown_subagent_type(self) -> None:
        """Calling an unregistered subagent type returns an error."""
        subagent = SubagentTool()
        result = await subagent.execute(prompt="Hello", subagent_type="nonexistent")
        assert "unknown subagent type" in result.lower()


class TestSubagentRegistryIntegration:
    @pytest.mark.asyncio
    async def test_parent_agent_calls_subagent(self) -> None:
        """Parent ReActAgent calls SubagentTool via tool call."""
        sub_llm = MockLLM([
            LLMResponse(content="Sub task done.", finish_reason="stop"),
        ])
        subagent_tool = SubagentTool(llm=sub_llm)

        parent_llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="task",
                        arguments='{"prompt": "Analyze the file"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Analysis: all good.", finish_reason="stop"),
        ])

        parent_tools = ToolRegistry()
        parent_tools.register(subagent_tool)
        parent = ReActAgent(llm=parent_llm, tools=parent_tools)
        result = await parent.run("Analyze the project")
        assert "all good" in result


class TestSubagentAutoInjection:
    """Verify SubagentTool inherits LLM/hooks from parent ReActAgent."""

    @pytest.mark.asyncio
    async def test_llm_auto_injected(self) -> None:
        """SubagentTool without explicit LLM inherits LLM via _inject_context."""
        child_llm = MockLLM([
            LLMResponse(content="Sub result.", finish_reason="stop"),
        ])
        tool = SubagentTool()
        tool._inject_context(child_llm, None)
        result = await tool.execute(prompt="Hello")
        assert result == "Sub result."

    @pytest.mark.asyncio
    async def test_explicit_llm_overrides_injection(self) -> None:
        """Explicit LLM on SubagentTool takes priority over injection."""
        explicit_llm = MockLLM([
            LLMResponse(content="Explicit result.", finish_reason="stop"),
        ])
        parent_llm = MockLLM([])

        subagent = SubagentTool(llm=explicit_llm)

        parent_tools = ToolRegistry()
        parent_tools.register(subagent)
        _ = ReActAgent(llm=parent_llm, tools=parent_tools)

        result = await subagent.execute(prompt="Hello")
        assert result == "Explicit result."

    @pytest.mark.asyncio
    async def test_hooks_auto_injected(self) -> None:
        """SubagentTool inherits hooks from parent via _inject_context."""
        from zero_agent.hooks.registry import HookRegistry
        from zero_agent.hooks.types import AgentEndContext, EventType

        hooks = HookRegistry()
        results: list[str] = []

        @hooks.on(EventType.AGENT_END)
        async def track_end(ctx: AgentEndContext):
            results.append(ctx.result)

        child_llm = MockLLM([
            LLMResponse(content="Hooked result.", finish_reason="stop"),
        ])
        tool = SubagentTool()
        tool._inject_context(child_llm, hooks)
        result = await tool.execute(prompt="Hello")
        assert result == "Hooked result."
        assert results == ["Hooked result."]


class TestSubagentRecursionPrevention:
    """Verify sub-agent cannot spawn further sub-agents."""

    @pytest.mark.asyncio
    async def test_subagent_blocks_recursive_call(self) -> None:
        """Sub-agent's toolset filters out SubagentTool to prevent recursion."""
        sub_llm = MockLLM([
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="task",
                        arguments='{"prompt": "nested"}',
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done after tool error.", finish_reason="stop"),
        ])
        parent_tools = ToolRegistry()
        parent_tools.register(SubagentTool(llm=sub_llm))

        registry = SubagentRegistry()
        registry.register(Subagent(
            name="recursive",
            description="Recursive subagent",
            system_prompt=_system_prompt,
            allowed_tools=["task"],
        ))
        subagent = SubagentTool(llm=sub_llm, subagents=registry)
        subagent._inject_context(sub_llm, None, parent_tools)
        result = await subagent.execute(prompt="Try recursion", subagent_type="recursive")
        assert "Done after tool error" in result


class TestSubagentRegistry:
    """Unit tests for SubagentRegistry."""

    def test_register_and_get(self) -> None:
        registry = SubagentRegistry()
        sub = Subagent(
            name="custom",
            description="A custom subagent",
            system_prompt="You are custom.",
        )
        registry.register(sub)
        assert registry.get("custom") is sub

    def test_get_missing_raises_key_error(self) -> None:
        registry = SubagentRegistry()
        with pytest.raises(KeyError):
            registry.get("nonexistent")

    def test_contains(self) -> None:
        registry = SubagentRegistry()
        assert "general" not in registry
        registry.register(GENERAL_SUBAGENT)
        assert "general" in registry

    def test_len(self) -> None:
        registry = SubagentRegistry()
        assert len(registry) == 0
        registry.register(GENERAL_SUBAGENT)
        assert len(registry) == 1

    def test_register_overwrites_by_name(self) -> None:
        registry = SubagentRegistry()
        first = Subagent(name="a", description="1", system_prompt="...")
        second = Subagent(name="a", description="2", system_prompt="...")
        registry.register(first)
        registry.register(second)
        assert registry.get("a") is second
        assert len(registry) == 1

    def test_with_defaults(self) -> None:
        registry = SubagentRegistry.with_defaults()
        assert len(registry) == 2
        assert "general" in registry
        assert "explore" in registry

    def test_names(self) -> None:
        registry = SubagentRegistry()
        registry.register(Subagent(name="b", description="...", system_prompt="..."))
        registry.register(Subagent(name="a", description="...", system_prompt="..."))
        assert registry.names() == ["a", "b"]

    def test_iter(self) -> None:
        registry = SubagentRegistry()
        registry.register(Subagent(name="x", description="...", system_prompt="..."))
        registry.register(Subagent(name="y", description="...", system_prompt="..."))
        names = {s.name for s in registry}
        assert names == {"x", "y"}


class TestSubagentToolCustomRegistry:
    """SubagentTool accepts an external SubagentRegistry."""

    @pytest.mark.asyncio
    async def test_custom_registry_with_worker_subagent(self) -> None:
        llm = MockLLM([
            LLMResponse(content="Custom sub done.", finish_reason="stop"),
        ])
        registry = SubagentRegistry()
        registry.register(Subagent(
            name="worker",
            description="Worker subagent",
            system_prompt="You are a worker.",
        ))
        tool = SubagentTool(llm=llm, subagents=registry)
        result = await tool.execute(prompt="Work", subagent_type="worker")
        assert result == "Custom sub done."

    @pytest.mark.asyncio
    async def test_custom_registry_still_has_general(self) -> None:
        """Even with an empty custom registry, "general" is always present."""
        llm = MockLLM([
            LLMResponse(content="General result.", finish_reason="stop"),
        ])
        registry = SubagentRegistry()
        tool = SubagentTool(llm=llm, subagents=registry)
        result = await tool.execute(prompt="Hello", subagent_type="general")
        assert result == "General result."

    def test_constructor_does_not_mutate_caller_registry(self) -> None:
        """Passing a registry to SubagentTool does not mutate the original."""
        registry = SubagentRegistry()
        registry.register(Subagent(
            name="worker",
            description="Worker",
            system_prompt="...",
        ))
        assert len(registry) == 1
        SubagentTool(subagents=registry)
        assert len(registry) == 1
        assert "general" not in registry
        assert "explore" not in registry

    def test_allowed_tools_rejects_non_strings(self) -> None:
        """allowed_tools must contain only strings."""
        with pytest.raises(TypeError, match="allowed_tools must contain only strings"):
            Subagent(
                name="bad",
                description="Bad subagent",
                system_prompt="...",
                allowed_tools=["ok", 123],
            )


class TestSubagentSystemPrompt:
    """Verify subagent types appear in the agent's system prompt."""

    @pytest.mark.asyncio
    async def test_system_prompt_includes_subagent_index(self) -> None:
        llm = MockLLM([
            LLMResponse(content="OK.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(SubagentTool(llm=llm))
        agent = ReActAgent(llm=llm, tools=tools)
        assert "Available sub-agent types:" in agent.system_prompt
        assert "- general:" in agent.system_prompt
        assert "- explore:" in agent.system_prompt
        assert "Use the 'task' tool" in agent.system_prompt
