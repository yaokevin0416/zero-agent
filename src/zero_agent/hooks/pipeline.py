from __future__ import annotations

from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext


class HookPipeline:
    """Recursive middleware pipeline — onion model.

    Execution: ``mw1(mw2(mw3(actual_handler)))``

    Each middleware wraps the next one.  Middleware can modify the context,
    skip the downstream chain, or transform the return value.

    Usage::

        pipeline = HookPipeline()
        pipeline.add(logging_mw)
        pipeline.add(auth_mw)

        result = await pipeline.run(ctx, lambda c: llm.chat(c.input))
    """

    def __init__(self) -> None:
        self.middlewares: list[MiddlewareHook] = []

    def add(self, middleware: MiddlewareHook) -> None:
        """Append *middleware* to the pipeline."""
        self.middlewares.append(middleware)

    async def run(
        self,
        ctx: HookContext,
        final_handler: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        """Execute the pipeline.

        *final_handler* is the innermost callable — the "actual work" that
        middleware wraps (e.g. ``llm.chat`` or ``tool.execute``).
        """
        async def call_next(index: int, ctx: HookContext) -> Any:
            if index >= len(self.middlewares):
                return await final_handler(ctx)
            middleware = self.middlewares[index]
            return await middleware.handle(
                ctx,
                lambda c: call_next(index + 1, c),
            )

        return await call_next(0, ctx)
