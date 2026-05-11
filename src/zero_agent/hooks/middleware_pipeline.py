from __future__ import annotations

import logging
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import AgentInterrupted
from zero_agent.hooks.policies import HookErrorPolicy

logger = logging.getLogger(__name__)


class MiddlewarePipeline:
    """Recursive middleware pipeline — onion model.

    Execution: ``mw1(mw2(mw3(actual_handler)))``

    Each middleware wraps the next one.  Middleware can modify the context,
    skip the downstream chain, or transform the return value.

    Error handling follows each middleware's :class:`HookErrorPolicy`:
    - ``FAIL_OPEN`` — exception is swallowed; the pipeline continues.
    - ``FAIL_CLOSE`` — exception propagates and aborts the pipeline.
    :class:`AgentInterrupted` **always** propagates regardless of policy.

    Usage::

        pipeline = MiddlewarePipeline()
        pipeline.add(logging_mw)
        pipeline.add(auth_mw, error_policy=HookErrorPolicy.FAIL_CLOSE)

        result = await pipeline.run(ctx, lambda c: llm.chat(c.input))
    """

    def __init__(self) -> None:
        self._items: list[tuple[MiddlewareHook, HookErrorPolicy]] = []

    def add(
        self,
        middleware: MiddlewareHook,
        *,
        error_policy: HookErrorPolicy = HookErrorPolicy.FAIL_OPEN,
    ) -> None:
        """Append *middleware* to the pipeline with *error_policy*."""
        self._items.append((middleware, error_policy))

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
            if index >= len(self._items):
                return await final_handler(ctx)
            middleware, error_policy = self._items[index]
            _called = False
            _resolved: Any = None

            async def _next(c: HookContext) -> Any:
                nonlocal _called, _resolved
                _resolved = await call_next(index + 1, c)
                _called = True
                return _resolved

            try:
                return await middleware.handle(ctx, _next)
            except AgentInterrupted:
                raise  # always propagate
            except Exception as exc:
                if error_policy == HookErrorPolicy.FAIL_CLOSE:
                    raise
                logger.warning(
                    "Middleware [%s] failed with %s: %s — "
                    "skipping (FAIL_OPEN).",
                    ctx.event_name,
                    type(exc).__name__,
                    exc,
                )
                if _called:
                    return _resolved  # next already executed, use its result
                return await call_next(index + 1, ctx)  # skip this middleware

        return await call_next(0, ctx)
