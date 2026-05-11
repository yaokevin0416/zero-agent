from __future__ import annotations

import logging

from zero_agent.hooks.base import EventHook
from zero_agent.hooks.context import HookContext

logger = logging.getLogger(__name__)


class EventPipeline:
    """Sequential execution of event hooks — fire-and-forget observer model.

    Unlike :class:`MiddlewarePipeline` (which uses the onion model for middleware),
    event hooks are called one after another.  Each hook receives the context
    but cannot modify the pipeline or return a value.  Errors in one hook
    are isolated and do not affect subsequent hooks.

    Usage::

        pipeline = EventPipeline()
        pipeline.add(logging_hook)
        pipeline.add(metrics_hook)
        await pipeline.run(ctx)
    """

    def __init__(self) -> None:
        self._handlers: list[EventHook] = []

    def add(self, handler: EventHook) -> None:
        """Append *handler* to the pipeline."""
        self._handlers.append(handler)

    async def run(self, ctx: HookContext) -> None:
        """Execute all handlers sequentially.

        Exceptions from individual handlers are logged and isolated;
        they do not prevent subsequent handlers from running.
        """
        for handler in self._handlers:
            try:
                await handler.on_event(ctx)
            except Exception:
                logger.exception(
                    "EventHook [%s] failed — skipping.",
                    handler.__class__.__name__,
                )
