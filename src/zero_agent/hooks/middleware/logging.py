from __future__ import annotations

import logging
import time
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext

logger = logging.getLogger(__name__)


def _truncate(obj: Any, max_len: int = 200) -> str:
    text = str(obj)
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


class LoggingMiddleware(MiddlewareHook):
    """Middleware that logs context input / output and execution duration.

    Logs at INFO level for normal completion, ERROR for exceptions.
    """

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        start = time.monotonic()
        logger.info("[%s] start  input=%s", ctx.event_name, _truncate(ctx.input))
        try:
            result = await next_call(ctx)
            duration = time.monotonic() - start
            logger.info(
                "[%s] done  %.3fs  output=%s",
                ctx.event_name,
                duration,
                _truncate(result),
            )
            return result
        except Exception:
            duration = time.monotonic() - start
            logger.exception("[%s] fail  %.3fs", ctx.event_name, duration)
            raise
