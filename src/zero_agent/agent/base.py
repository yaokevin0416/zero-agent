from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from zero_agent.runtime.interrupt.exceptions import AgentInterrupted


class BaseAgent(ABC):
    """Abstract base class for all agents.

    Subclasses must implement :meth:`stream`. The :meth:`run` method is
    a convenience wrapper that collects all streamed chunks.
    """

    @abstractmethod
    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the agent's intermediate and final output as it runs."""
        ...

    async def run(self, prompt: str) -> str:
        """Run the agent on a prompt and return the final answer.

        Default implementation collects all chunks from :meth:`stream`.
        If :class:`AgentInterrupted` is raised, returns the accumulated
        output up to the interruption point.
        """
        parts: list[str] = []
        try:
            async for chunk in self.stream(prompt):
                parts.append(chunk)
        except AgentInterrupted:
            pass
        return "".join(parts)