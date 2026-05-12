from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Awaitable
from typing import Any

from zero_agent.hooks.base import (
    EventHook,
    HookRegistration,
    HookType,
    MiddlewareHook,
    StreamHook,
)
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.event_pipeline import EventPipeline
from zero_agent.hooks.middleware_pipeline import MiddlewarePipeline
from zero_agent.hooks.policies import HookErrorPolicy
from zero_agent.hooks.scopes import match_scope
from zero_agent.hooks.stream_pipeline import StreamPipeline
from zero_agent.llm.types import LLMResponse


class HookManager:
    """Central registry that groups hooks by event and builds pipelines.

    Hooks can be :class:`EventHook` (fire-and-forget observers),
    :class:`MiddlewareHook` (onion-model pipeline wrappers), or
    :class:`StreamHook` (streaming iterator wrappers).

    Usage::

        manager = HookManager()

        # Event hooks (fire-and-forget):
        manager.register_event("after_llm", LoggingEventHook(), name="log")

        # Middleware hooks (onion model):
        manager.register_middleware("on_llm_call", AuthMiddleware(), name="auth",
                         priority=0, scope="llm:*")

        # Stream hooks:
        manager.register_stream("on_llm_stream", LoggingStreamHook(), name="log_stream")

        # Fire event hooks:
        await manager.emit("after_llm", ctx)

        # Run middleware pipeline:
        result = await manager.dispatch("on_llm_call", ctx, lambda c: llm.chat(c.input))

        # Run stream pipeline:
        async for chunk in manager.stream("on_llm_stream", ctx, llm_stream):
            print(chunk.event_type, chunk.content)
    """

    def __init__(self) -> None:
        self._registrations: dict[str, list[HookRegistration]] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_middleware(
        self,
        event: str,
        hook: MiddlewareHook,
        *,
        name: str | None = None,
        priority: int = 100,
        scope: str = "*",
        error_policy: HookErrorPolicy = HookErrorPolicy.FAIL_OPEN,
    ) -> HookRegistration:
        """Register *hook* for lifecycle *event*.

        *hook* must be a :class:`MiddlewareHook` instance.

        Returns the :class:`HookRegistration` for later unregistration.
        """
        registration = HookRegistration(
            name=name or str(id(hook)),
            event=event,
            hook=hook,
            priority=priority,
            scope=scope,
            error_policy=error_policy,
        )
        self._registrations.setdefault(event, []).append(registration)
        self._registrations[event].sort(key=lambda r: r.priority)
        return registration

    def register_event(
        self,
        event: str,
        handler: EventHook,
        *,
        name: str | None = None,
        priority: int = 100,
        scope: str = "*",
    ) -> HookRegistration:
        """Register a fire-and-forget :class:`EventHook` for lifecycle *event*.

        Event hooks observe without being able to modify or abort the pipeline.

        Returns the :class:`HookRegistration` for later unregistration.
        """
        registration = HookRegistration(
            name=name or handler.__class__.__name__,
            event=event,
            hook=handler,
            priority=priority,
            scope=scope,
            hook_type=HookType.EVENT,
        )
        self._registrations.setdefault(event, []).append(registration)
        self._registrations[event].sort(key=lambda r: r.priority)
        return registration

    def register_stream(
        self,
        event: str,
        hook: StreamHook,
        *,
        name: str | None = None,
        priority: int = 100,
        scope: str = "*",
    ) -> HookRegistration:
        """Register a :class:`StreamHook` for lifecycle *event*.

        Stream hooks wrap an ``AsyncIterator[LLMResponse]`` to transform
        or observe streaming LLM output.

        Returns the :class:`HookRegistration` for later unregistration.
        """
        registration = HookRegistration(
            name=name or type(hook).__name__,
            event=event,
            hook=hook,
            priority=priority,
            scope=scope,
            hook_type=HookType.STREAM,
        )
        self._registrations.setdefault(event, []).append(registration)
        self._registrations[event].sort(key=lambda r: r.priority)
        return registration

    def unregister(self, name: str) -> None:
        """Remove the hook registration identified by *name*."""
        for registrations in self._registrations.values():
            for i, reg in enumerate(registrations):
                if reg.name == name:
                    del registrations[i]
                    return

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_registrations(
        self, event: str, *, scope: str | None = None
    ) -> list[HookRegistration]:
        """Return enabled registrations for *event* sorted by priority.

        When *scope* is given, only registrations whose ``scope`` pattern
        matches *scope* are returned (``"*"`` always matches).
        """
        registrations = self._registrations.get(event, [])
        result: list[HookRegistration] = []
        for r in registrations:
            if not r.enabled:
                continue
            if scope is not None and r.scope != "*" and not match_scope(r.scope, scope):
                continue
            result.append(r)
        return result

    def has_hooks(
        self, event: str, *, scope: str | None = None
    ) -> bool:
        """Return ``True`` if at least one enabled hook is registered."""
        return bool(self.get_registrations(event, scope=scope))

    def clear(self, event: str | None = None) -> None:
        """Remove hooks.  ``event=None`` clears all events."""
        if event is None:
            self._registrations.clear()
        else:
            self._registrations.pop(event, None)

    # ------------------------------------------------------------------
    # Pipeline building
    # ------------------------------------------------------------------

    def build_middleware_pipeline(
        self, event: str, *, scope: str | None = None
    ) -> MiddlewarePipeline:
        """Build a :class:`MiddlewarePipeline` for *event* (middleware hooks only).

        When *scope* is given, hooks are filtered to those whose ``scope``
        pattern matches *scope*.

        Hooks are added in priority order with per-registration
        :class:`HookErrorPolicy`.
        """
        pipeline = MiddlewarePipeline()
        for reg in self.get_registrations(event, scope=scope):
            if isinstance(reg.hook, MiddlewareHook):
                pipeline.add(reg.hook, error_policy=reg.error_policy)
        return pipeline

    def build_event_pipeline(
        self, event: str, *, scope: str | None = None
    ) -> EventPipeline:
        """Build an :class:`EventPipeline` for *event* (event hooks only).

        When *scope* is given, hooks are filtered to those whose ``scope``
        pattern matches *scope*.
        """
        pipeline = EventPipeline()
        for reg in self.get_registrations(event, scope=scope):
            if isinstance(reg.hook, EventHook):
                pipeline.add(reg.hook)
        return pipeline

    def build_stream_pipeline(
        self, event: str, *, scope: str | None = None
    ) -> StreamPipeline:
        """Build a :class:`StreamPipeline` for *event* (stream hooks only).

        When *scope* is given, hooks are filtered to those whose ``scope``
        pattern matches *scope*.

        Hooks are added in priority order.
        """
        pipeline = StreamPipeline()
        for reg in self.get_registrations(event, scope=scope):
            if isinstance(reg.hook, StreamHook):
                pipeline.add(reg.hook)
        return pipeline

    async def emit(self, event: str, ctx: HookContext) -> None:
        """Fire all registered event hooks for *event*.

        Each :class:`EventHook` receives the context but cannot modify
        or abort the pipeline.  Errors are isolated per-hook.
        """
        pipeline = self.build_event_pipeline(event)
        await pipeline.run(ctx)

    async def dispatch(
        self,
        event: str,
        ctx: HookContext,
        target: Callable[[HookContext], Awaitable[Any]],
        *,
        scope: str | None = None,
    ) -> Any:
        """Run the middleware pipeline for *event*, wrapping *target*.

        Middleware hooks execute in onion-model order (priority ascending).
        *target* is the innermost handler — the "actual work" (e.g.
        ``llm.chat`` or ``tool.execute``).

        Usage::

            result = await manager.dispatch(
                "on_llm_call", ctx,
                lambda c: llm.chat(c.input),
                scope="llm:gpt-4",
            )
        """
        pipeline = self.build_middleware_pipeline(event, scope=scope)
        return await pipeline.run(ctx, target)

    async def stream(
        self,
        event: str,
        ctx: HookContext,
        stream: AsyncIterator[LLMResponse],
        *,
        scope: str | None = None,
    ) -> AsyncIterator[LLMResponse]:
        """Run the stream pipeline for *event*, wrapping *stream*.

        Stream hooks execute in onion-model order (priority ascending),
        wrapping the upstream ``AsyncIterator[LLMResponse]``.

        Usage::

            async for chunk in manager.stream(
                "on_llm_stream", ctx, llm_stream,
                scope="llm:gpt-4",
            ):
                print(chunk.event_type, chunk.content)
        """
        pipeline = self.build_stream_pipeline(event, scope=scope)
        async for chunk in pipeline.run(ctx, stream):
            yield chunk
