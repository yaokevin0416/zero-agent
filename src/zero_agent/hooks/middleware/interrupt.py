from __future__ import annotations

import asyncio
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import AgentInterrupted


class InterruptMiddleware(MiddlewareHook):
    """Middleware that checks an interrupt signal before proceeding.

    When the internal ``asyncio.Event`` is set, raises
    :class:`AgentInterrupted` to cancel the pipeline.

    Usage::

        interrupt_mw = InterruptMiddleware()
        manager.register("before_llm", interrupt_mw, name="interrupt")

        # Later, from another coroutine:
        interrupt_mw.interrupt()
    """

    def __init__(self, interrupt_event: asyncio.Event | None = None) -> None:
        self.interrupt_event = interrupt_event or asyncio.Event()

    def interrupt(self) -> None:
        """Signal that the agent should be interrupted."""
        self.interrupt_event.set()

    def reset(self) -> None:
        """Clear the interrupt signal."""
        self.interrupt_event.clear()

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        if self.interrupt_event.is_set():
            ctx.cancelled = True
            raise AgentInterrupted()
        return await next_call(ctx)
