from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator


class BaseAgent(ABC):
    """Abstract base class for all agents."""

    @abstractmethod
    async def run(self, prompt: str) -> str:
        """Run the agent on a prompt and return the final answer."""
        ...

    @abstractmethod
    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the agent's intermediate and final output as it runs."""
        ...