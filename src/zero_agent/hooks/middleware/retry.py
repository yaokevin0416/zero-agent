from __future__ import annotations

import asyncio
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext


class RetryMiddleware(MiddlewareHook):
    """Middleware that retries the downstream call on failure.

    Retries with exponential backoff: ``delay = backoff_base ** attempt``.

    Usage::

        manager.register_middleware("on_llm_call", RetryMiddleware(retries=3))
    """

    def __init__(
        self,
        retries: int = 3,
        backoff_base: float = 2.0,
    ) -> None:
        self.retries = retries
        self.backoff_base = backoff_base

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return await next_call(ctx)
            except Exception as exc:
                last_error = exc
                if attempt < self.retries:
                    delay = self.backoff_base ** attempt
                    await asyncio.sleep(delay)
        raise last_error  # type: ignore[misc]
