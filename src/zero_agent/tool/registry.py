from __future__ import annotations

from collections.abc import Iterator

from zero_agent.llm.types import ToolDefinition
from zero_agent.tool.base import BaseTool


class ToolRegistry:
    """Central registry for managing tools by name."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool. Overwrites if a tool with the same name exists."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        """Return a tool by name. Raises KeyError if not found."""
        return self._tools[name]

    def get_definitions(self) -> list[ToolDefinition]:
        """Return ToolDefinition objects for all registered tools."""
        return [
            ToolDefinition(
                name=t.name,
                description=t.description,
                parameters=t.parameters,
            )
            for t in self._tools.values()
        ]

    async def execute(self, name: str, **kwargs) -> str:
        """Look up a tool by name and execute it."""
        tool = self.get(name)
        return await tool.execute(**kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[BaseTool]:
        return iter(self._tools.values())

