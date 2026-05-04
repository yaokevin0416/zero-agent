from __future__ import annotations

import pytest

from zero_agent.tool.builtin.todowrite import TodoWriteTool
from zero_agent.tool.registry import ToolRegistry


class TestTodoWriteTool:
    @pytest.fixture
    def tool(self) -> TodoWriteTool:
        return TodoWriteTool()

    @pytest.mark.asyncio
    async def test_creates_todo_list(self, tool: TodoWriteTool) -> None:
        todos = [
            {"content": "Task A", "status": "pending", "priority": "high"},
            {"content": "Task B", "status": "pending", "priority": "medium"},
        ]
        result = await tool.execute(todos=todos)
        assert "2 pending" in result
        assert "Task A" in result
        assert "Task B" in result
        assert "[ ]" in result

    @pytest.mark.asyncio
    async def test_empty_todo_list(self, tool: TodoWriteTool) -> None:
        result = await tool.execute(todos=[])
        assert "No tasks." in result

    @pytest.mark.asyncio
    async def test_updates_status(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
        ])
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "in_progress", "priority": "high"},
        ])
        assert "[~]" in result

    @pytest.mark.asyncio
    async def test_completes_task(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "Task A", "status": "in_progress", "priority": "high"},
        ])
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "completed", "priority": "high"},
        ])
        assert "[x]" in result

    @pytest.mark.asyncio
    async def test_cancels_task(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "low"},
        ])
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "cancelled", "priority": "low"},
        ])
        assert "[-]" in result

    @pytest.mark.asyncio
    async def test_adds_and_removes_tasks(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
        ])
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "completed", "priority": "high"},
            {"content": "Task B", "status": "pending", "priority": "medium"},
        ])
        assert "1 completed, 1 pending" in result
        assert "Task A" in result
        assert "Task B" in result

        result = await tool.execute(todos=[
            {"content": "Task B", "status": "completed", "priority": "medium"},
        ])
        assert "Task B" in result
        assert "Task A" not in result

    @pytest.mark.asyncio
    async def test_priority_change(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "low"},
        ])
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
        ])
        assert "[high]" in result
        assert "[low]" not in result

    @pytest.mark.asyncio
    async def test_unchanged_same_output(self, tool: TodoWriteTool) -> None:
        result1 = await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
        ])
        result2 = await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
        ])
        assert result1 == result2

    @pytest.mark.asyncio
    async def test_preserves_llm_order(self, tool: TodoWriteTool) -> None:
        todos = [
            {"content": "First", "status": "pending", "priority": "high"},
            {"content": "Second", "status": "completed", "priority": "low"},
            {"content": "Third", "status": "in_progress", "priority": "medium"},
        ]
        result = await tool.execute(todos=todos)
        lines = result.split("\n")
        todo_lines = [line for line in lines if line.startswith("  [")]
        assert len(todo_lines) == 3
        assert "First" in todo_lines[0]
        assert "Second" in todo_lines[1]
        assert "Third" in todo_lines[2]

    @pytest.mark.asyncio
    async def test_normalizes_extra_keys(self, tool: TodoWriteTool) -> None:
        result = await tool.execute(todos=[
            {
                "content": "Task A",
                "status": "pending",
                "priority": "high",
                "extra_field": "should be stripped",
            },
        ])
        assert "Task A" in result

    @pytest.mark.asyncio
    async def test_rejects_duplicate_content(self, tool: TodoWriteTool) -> None:
        result = await tool.execute(todos=[
            {"content": "Task A", "status": "pending", "priority": "high"},
            {"content": "Task A", "status": "in_progress", "priority": "low"},
        ])
        assert "Error" in result
        assert "duplicate" in result.lower()
        assert "'Task A'" in result

    @pytest.mark.asyncio
    async def test_preserves_input_order(self, tool: TodoWriteTool) -> None:
        await tool.execute(todos=[
            {"content": "B task", "status": "pending", "priority": "medium"},
            {"content": "A task", "status": "pending", "priority": "medium"},
        ])
        assert tool._todos[0]["content"] == "B task"
        assert tool._todos[1]["content"] == "A task"

    def test_to_definition(self, tool: TodoWriteTool) -> None:
        defn = tool.to_definition()
        assert defn["type"] == "function"
        assert defn["function"]["name"] == "todowrite"


class TestTodoWriteRegistry:
    @pytest.fixture
    def registry(self) -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(TodoWriteTool())
        return reg

    def test_register_and_get(self, registry: ToolRegistry) -> None:
        tool = registry.get("todowrite")
        assert tool.name == "todowrite"

    @pytest.mark.asyncio
    async def test_execute_through_registry(self, registry: ToolRegistry) -> None:
        result = await registry.execute(
            "todowrite",
            todos=[{"content": "Do it", "status": "pending", "priority": "high"}],
        )
        assert "1 pending" in result
        assert "Do it" in result
