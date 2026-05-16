from __future__ import annotations

from collections.abc import AsyncIterator

from zero_agent.hooks.accumulator import Accumulator
from zero_agent.hooks.base import StreamHook
from zero_agent.hooks.context import HookContext
from zero_agent.llm.types import LLMResponse


class AgentStreamAccumulator(StreamHook):
    """StreamHook that accumulates content, reasoning, and tool_calls
    via :class:`Accumulator` stored in ``ctx.state["accumulator"]``.

    Creates a fresh :class:`Accumulator` instance before the first
    chunk, updates it on every chunk, and stores it on the context so the
    agent can read the accumulated result after the stream completes.
    """

    async def process(
        self,
        ctx: HookContext,
        stream: AsyncIterator[LLMResponse],
    ) -> AsyncIterator[LLMResponse]:
        accumulator = Accumulator()
        ctx.state["accumulator"] = accumulator
        async for chunk in stream:
            accumulator.update(chunk)
            yield chunk
