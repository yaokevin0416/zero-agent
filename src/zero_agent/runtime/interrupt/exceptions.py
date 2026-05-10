from __future__ import annotations


class AgentInterrupted(Exception):
    """Raised to cooperatively cancel an agent run.

    Unlike ``asyncio.CancelledError``, this is a normal exception that
    the agent runtime catches at cooperative cancellation points.
    The ``reason`` string describes why the agent was interrupted.
    """

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason
        super().__init__(f"Agent interrupted: {reason}")
