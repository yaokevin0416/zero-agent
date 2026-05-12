from __future__ import annotations

from collections.abc import AsyncIterator
import tempfile
from pathlib import Path

import pytest

from zero_agent.agent.task import TaskTool
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMEventType, LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.tool.base import BaseTool
from zero_agent.tool.registry import ToolRegistry


def _write_agent(
    dir_path: Path,
    name: str,
    description: str,
    body: str = "",
    tools: list[str] | None = None,
) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    lines = [f"---", f"name: {name}", f"description: {description}"]
    if tools is not None:
        lines.append("tools:")
        for t in tools:
            lines.append(f"  - {t}")
    lines.append("---")
    if body:
        lines.append(body)
    file_path = dir_path / f"{name}.md"
    file_path.write_text("\n".join(lines), encoding="utf-8")
    return file_path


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


class EchoTool(BaseTool):
    """Simple tool that echoes its input for testing."""

    name = "echo"
    description = "Echo the input string."
    parameters = {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "Text to echo"},
        },
        "required": ["text"],
    }

    async def execute(self, *, text: str) -> str:
        return f"echo: {text}"


class TestTaskTool:
    """Tests for the TaskTool."""

    @pytest.mark.asyncio
    async def test_unknown_subagent_type(self) -> None:
        """Execute raises when subagent_type is unknown."""
        with tempfile.TemporaryDirectory() as tmpdir:
            task_tool = TaskTool(llm=MockLLM([]), tool_registry=ToolRegistry(), agent_dirs=[tmpdir])
            result = await task_tool.execute(
                description="test",
                prompt="do something",
                subagent_type="nonexistent",
            )
            assert "Unknown agent type" in result

    @pytest.mark.asyncio
    async def test_filter_tools_restricted(self) -> None:
        """Subagent with restricted tools only gets specified tools."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "test_agent", "Test agent", tools=["echo"])

            full_registry = ToolRegistry()
            full_registry.register(EchoTool())

            task_tool = TaskTool(llm=MockLLM([]), tool_registry=full_registry, agent_dirs=[tmpdir])

            config = task_tool._lookup("test_agent")
            filtered = task_tool._filter_tools(config)
            assert "echo" in filtered
            assert "nonexistent" not in filtered

    @pytest.mark.asyncio
    async def test_filter_tools_exclude_unregistered(self) -> None:
        """Requesting a tool not in the full registry is silently ignored."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "test_agent", "Test agent", tools=["echo", "missing_tool"])

            full_registry = ToolRegistry()
            full_registry.register(EchoTool())

            task_tool = TaskTool(llm=MockLLM([]), tool_registry=full_registry, agent_dirs=[tmpdir])

            config = task_tool._lookup("test_agent")
            filtered = task_tool._filter_tools(config)
            assert "echo" in filtered
            assert "missing_tool" not in filtered

    @pytest.mark.asyncio
    async def test_filter_tools_allow_all(self) -> None:
        """tools=None includes all tools from the full registry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "test_agent", "Test agent")

            full_registry = ToolRegistry()
            full_registry.register(EchoTool())

            task_tool = TaskTool(llm=MockLLM([]), tool_registry=full_registry, agent_dirs=[tmpdir])

            config = task_tool._lookup("test_agent")
            filtered = task_tool._filter_tools(config)
            assert "echo" in filtered
            assert len(filtered) == 1

    @pytest.mark.asyncio
    async def test_basic_execution(self) -> None:
        """Task tool launches a subagent and returns its result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "basic", "A basic test agent.")

            llm = MockLLM([
                LLMResponse(content="Task completed successfully.", finish_reason="stop"),
            ])

            task_tool = TaskTool(llm=llm, tool_registry=ToolRegistry(), agent_dirs=[tmpdir])

            result = await task_tool.execute(
                description="test task",
                prompt="do something",
                subagent_type="basic",
            )

            assert "task_id:" in result
            assert "<task_result>" in result
            assert "Task completed successfully." in result
            assert "</task_result>" in result

    @pytest.mark.asyncio
    async def test_task_resumption(self) -> None:
        """Providing a task_id resumes the previous subagent session."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "resume", "Resumable agent.")

            llm = MockLLM([
                LLMResponse(content="First response.", finish_reason="stop"),
                LLMResponse(content="Resumed response.", finish_reason="stop"),
            ])

            task_tool = TaskTool(llm=llm, tool_registry=ToolRegistry(), agent_dirs=[tmpdir])

            result1 = await task_tool.execute(
                description="first",
                prompt="say first",
                subagent_type="resume",
            )
            assert "First response." in result1

            task_id = result1.split("task_id: ")[1].split(" ")[0]

            result2 = await task_tool.execute(
                description="second",
                prompt="continue",
                subagent_type="resume",
                task_id=task_id,
            )
            assert "Resumed response." in result2

    @pytest.mark.asyncio
    async def test_task_id_not_found(self) -> None:
        """Invalid task_id returns an error message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "basic", "A basic agent.")

            task_tool = TaskTool(llm=MockLLM([]), tool_registry=ToolRegistry(), agent_dirs=[tmpdir])

            result = await task_tool.execute(
                description="test",
                prompt="do something",
                subagent_type="basic",
                task_id="nonexistent_task_id",
            )
            assert "not found" in result

    @pytest.mark.asyncio
    async def test_dynamic_description(self) -> None:
        """Description includes available subagent names and descriptions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "alpha", "Alpha agent description.")
            _write_agent(Path(tmpdir), "beta", "Beta agent description.")

            task_tool = TaskTool(llm=MockLLM([]), tool_registry=ToolRegistry(), agent_dirs=[tmpdir])

            desc = task_tool.description
            assert "alpha" in desc
            assert "Alpha agent description" in desc
            assert "beta" in desc
            assert "Beta agent description" in desc
            assert "Available agent types" in desc

    @pytest.mark.asyncio
    async def test_to_definition(self) -> None:
        """to_definition returns the correct OpenAI-style dict."""
        task_tool = TaskTool(llm=MockLLM([]), tool_registry=ToolRegistry())

        definition = task_tool.to_definition()
        assert definition["type"] == "function"
        assert definition["function"]["name"] == "task"
        assert "general" in definition["function"]["description"]
        assert "explore" in definition["function"]["description"]
        assert "subagent_type" in definition["function"]["parameters"]["properties"]
        assert "description" in definition["function"]["parameters"]["required"]
        assert "prompt" in definition["function"]["parameters"]["required"]
        assert "subagent_type" in definition["function"]["parameters"]["required"]
        assert "task_id" not in definition["function"]["parameters"]["required"]
        assert "command" not in definition["function"]["parameters"]["required"]

    @pytest.mark.asyncio
    async def test_subagent_tool_call_loop(self) -> None:
        """Subagent can call a tool, get result, then produce final answer."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "tool_user", "Agent that uses tools.", tools=["echo"])

            full_registry = ToolRegistry()
            full_registry.register(EchoTool())

            llm = MockLLM([
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(id="call_1", name="echo", arguments='{"text": "hello world"}')
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="Got echo result and finished.", finish_reason="stop"),
            ])

            task_tool = TaskTool(llm=llm, tool_registry=full_registry, agent_dirs=[tmpdir])

            result = await task_tool.execute(
                description="echo task",
                prompt="use echo tool",
                subagent_type="tool_user",
            )

            assert "task_id:" in result
            assert "Got echo result and finished." in result

    @pytest.mark.asyncio
    async def test_subagent_uses_its_own_memory(self) -> None:
        """Subagent has isolated memory from the parent agent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "mem_agent", "Agent with memory.")

            llm = MockLLM([
                LLMResponse(content="Response 1.", finish_reason="stop"),
                LLMResponse(content="Response 2 (with context).", finish_reason="stop"),
            ])

            task_tool = TaskTool(llm=llm, tool_registry=ToolRegistry(), agent_dirs=[tmpdir])

            result1 = await task_tool.execute(
                description="first msg",
                prompt="remember this number: 42",
                subagent_type="mem_agent",
            )
            task_id = result1.split("task_id: ")[1].split(" ")[0]

            result2 = await task_tool.execute(
                description="recall",
                prompt="what was the number?",
                subagent_type="mem_agent",
                task_id=task_id,
            )

            assert "Response 2" in result2

    @pytest.mark.asyncio
    async def test_subagent_error_propagation(self) -> None:
        """Errors during subagent execution are captured and returned."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent(Path(tmpdir), "basic", "Basic agent.")

            task_tool = TaskTool(
                llm=MockLLM([]),
                tool_registry=ToolRegistry(),
                agent_dirs=[tmpdir],
            )

            result = await task_tool.execute(
                description="error test",
                prompt="do something",
                subagent_type="basic",
            )

            assert "Error executing task" in result
