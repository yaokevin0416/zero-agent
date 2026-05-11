from __future__ import annotations

from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.runtime.interrupt.token import InterruptToken


class InterruptMiddleware(MiddlewareHook):
    """Middleware that checks an :class:`InterruptToken` before proceeding.

    When the token is set, raises :class:`AgentInterrupted` to cancel
    the pipeline.

    Usage::

        token = InterruptToken()
        interrupt_mw = InterruptMiddleware(token)
        manager.register_middleware("on_llm_call", interrupt_mw, name="interrupt")

        # Later, from another coroutine:
        token.interrupt(reason="user cancelled")
    """

    def __init__(self, token: InterruptToken | None = None) -> None:
        self.token = token or InterruptToken()

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        await self.token.check()
        return await next_call(ctx)
