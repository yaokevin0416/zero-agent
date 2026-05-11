from __future__ import annotations

from dataclasses import dataclass
from collections.abc import AsyncIterator, Callable, Awaitable
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from zero_agent.hooks.context import HookContext
from zero_agent.hooks.policies import HookErrorPolicy


class HookType(Enum):
    """Distinguishes fire-and-forget observers from pipeline wrappers.

    * ``EVENT`` — fire-and-forget observer hooks that receive context
      but cannot modify or abort the pipeline.
    * ``MIDDLEWARE`` — onion-model hooks that wrap the execution
      pipeline and can mutate context, short-circuit, or abort.
    * ``STREAM`` — streaming hooks that wrap an
      ``AsyncIterator[StreamEvent]`` and yield transformed events.
    """

    EVENT = "event"
    MIDDLEWARE = "middleware"
    STREAM = "stream"


@runtime_checkable
class EventHook(Protocol):
    """A fire-and-forget observer hook.

    Event hooks receive the context for inspection (logging, metrics,
    tracing, etc.) but cannot modify the pipeline or return a value.

    Unlike :class:`MiddlewareHook`, event hooks do **not** wrap execution
    and do **not** take a ``next_call`` argument.
    """

    async def on_event(self, ctx: HookContext) -> None: ...


@runtime_checkable
class MiddlewareHook(Protocol):
    """A middleware hook that wraps the execution pipeline (onion model).

    Middleware can:
    - Mutate ``ctx`` before / after calling ``next_call``.
    - Short-circuit by returning a value without calling ``next_call``.
    - Raise :class:`AgentInterrupted` to cancel the pipeline.
    """

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any: ...


@dataclass
class HookRegistration:
    """Metadata for a registered hook."""

    name: str
    event: str
    hook: MiddlewareHook | EventHook | StreamHook
    priority: int = 100
    scope: str = "*"
    enabled: bool = True
    error_policy: HookErrorPolicy = HookErrorPolicy.FAIL_OPEN
    hook_type: HookType = HookType.MIDDLEWARE


@dataclass
class StreamEvent:
    """A single event in a streaming pipeline.

    ``type`` categorises the payload (e.g. ``"token"``, ``"tool_chunk"``,
    ``"tool_call"``), and ``data`` carries the content.
    """

    type: str
    data: Any


@runtime_checkable
class StreamHook(Protocol):
    """Streaming middleware hook — wraps an async iterator.

    Unlike :class:`MiddlewareHook`, which takes a ``next_call`` and returns
    a single result (onion model), StreamHook wraps an
    ``AsyncIterator[StreamEvent]`` and yields transformed events.

    Usage::

        class LoggingStreamHook:
            async def process(self, ctx, stream):
                async for event in stream:
                    print(f"[{event.type}] {event.data}")
                    yield event
    """

    async def process(
        self,
        ctx: HookContext,
        stream: AsyncIterator[StreamEvent],
    ) -> AsyncIterator[StreamEvent]: ...
