from __future__ import annotations

import uuid
from collections.abc import Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext


class TracingMiddleware(MiddlewareHook):
    """Lightweight tracing middleware.

    Injects ``trace_id`` and ``span_id`` into ``ctx.metadata["tracing"]``.
    For production use with OpenTelemetry, subclass and override ``handle``.

    Usage::

        manager.register_middleware("on_llm_call", TracingMiddleware())
    """

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        tracing = ctx.metadata.setdefault("tracing", {})
        if "trace_id" not in tracing:
            tracing["trace_id"] = str(uuid.uuid4())
        tracing["span_id"] = str(uuid.uuid4())

        try:
            return await next_call(ctx)
        finally:
            pass  # span would close here in a real OTel impl
