from __future__ import annotations

import asyncio

from zero_agent.runtime.interrupt.exceptions import AgentInterrupted


class InterruptToken:
    """Cooperative cancellation token for the agent runtime.

    Wraps an ``asyncio.Event`` that external components can signal.
    The agent runtime and middleware check this token at key execution
    points via :meth:`check`.

    Usage::

        token = InterruptToken()
        middleware = InterruptMiddleware(token)

        # From another coroutine (e.g. a signal handler):
        token.interrupt(reason="user cancelled")
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self.reason: str | None = None

    def interrupt(self, reason: str | None = None) -> None:
        """Signal the token, causing pending :meth:`check` calls to raise."""
        self.reason = reason
        self._event.set()

    def is_interrupted(self) -> bool:
        """Return ``True`` if :meth:`interrupt` has been called."""
        return self._event.is_set()

    async def check(self) -> None:
        """Raise :class:`AgentInterrupted` if the token is set.

        Call this at cooperative cancellation points in the runtime
        loop and middleware pipelines.
        """
        if self.is_interrupted():
            if self.reason:
                raise AgentInterrupted(self.reason)
            raise AgentInterrupted()
