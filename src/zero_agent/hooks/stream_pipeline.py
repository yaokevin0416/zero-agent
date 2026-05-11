from __future__ import annotations

from collections.abc import AsyncIterator

from zero_agent.hooks.base import StreamEvent, StreamHook
from zero_agent.hooks.context import HookContext


class StreamPipeline:
    """Streaming middleware pipeline — onion-model iterator chaining.

    Hooks are applied in the order they are added, with the first hook
    wrapping the outermost layer::

        result = hook1.process(ctx, hook2.process(ctx, hook3.process(ctx, stream)))

    Usage::

        pipeline = StreamPipeline()
        pipeline.add(LoggingStreamHook())
        pipeline.add(TracingStreamHook())

        async for event in pipeline.run(ctx, llm_stream):
            print(event.type, event.data)
    """

    def __init__(self) -> None:
        self._hooks: list[StreamHook] = []

    def add(self, hook: StreamHook) -> None:
        """Append *hook* to the pipeline (outermost wrapper)."""
        self._hooks.append(hook)

    async def run(
        self,
        ctx: HookContext,
        stream: AsyncIterator[StreamEvent],
    ) -> AsyncIterator[StreamEvent]:
        """Chain *stream* through all hooks, yielding transformed events.

        Hooks execute outermost-first: the first ``add``-ed hook receives
        the raw stream from the caller, and the last ``add``-ed hook
        receives the stream from the actual producer.
        """
        wrapped = stream
        for hook in reversed(self._hooks):
            wrapped = hook.process(ctx, wrapped)
        async for event in wrapped:
            yield event
