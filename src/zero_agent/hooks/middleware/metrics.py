from __future__ import annotations

import time
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext


class MetricsMiddleware(MiddlewareHook):
    """Middleware that records execution duration and token usage.

    Results are stored in ``ctx.metadata["metrics"]``::

        {"duration": 1.234, "tokens": {"prompt": 150, "completion": 80}}
    """

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        start = time.monotonic()
        try:
            result = await next_call(ctx)
            duration = time.monotonic() - start
            metrics = ctx.metadata.setdefault("metrics", {})
            metrics["duration"] = duration
            self._record_tokens(ctx, metrics)
            return result
        except Exception:
            duration = time.monotonic() - start
            metrics = ctx.metadata.setdefault("metrics", {})
            metrics["duration"] = duration
            metrics["error"] = True
            raise

    @staticmethod
    def _record_tokens(ctx: HookContext, metrics: dict) -> None:
        """Extract token usage from ctx.output if it is an LLMResponse."""
        try:
            output = ctx.output
            usage = getattr(output, "usage", None)
            if usage is not None:
                metrics["tokens"] = {
                    "prompt": getattr(usage, "prompt_tokens", 0),
                    "completion": getattr(usage, "completion_tokens", 0),
                    "total": getattr(usage, "total_tokens", 0),
                }
        except Exception:
            pass
