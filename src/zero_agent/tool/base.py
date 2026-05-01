from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTool(ABC):
    """Abstract base class for all tools.

    Subclasses must define ``name``, ``description``, ``parameters`` (a JSON
    Schema dict), and implement :meth:`execute`.
    """

    name: str
    description: str
    parameters: dict  # JSON Schema

    @abstractmethod
    async def execute(self, **kwargs) -> str:
        """Run the tool with the given keyword arguments and return the result."""
        ...

    def to_definition(self) -> dict:
        """Return the OpenAI-style tool definition dict."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }