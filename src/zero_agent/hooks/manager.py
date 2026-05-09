from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from zero_agent.hooks.base import HookRegistration, MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.pipeline import HookPipeline


def _as_middleware(
    hook: MiddlewareHook | Callable[[HookContext], Coroutine[Any, Any, None]],
) -> MiddlewareHook:
    """Wrap a plain async ``(ctx) -> None`` callable as a MiddlewareHook."""
    if isinstance(hook, MiddlewareHook):
        return hook

    fn = hook

    class _Wrapped:
        async def handle(self, ctx: HookContext, next_call):
            await fn(ctx)
            return await next_call(ctx)

    return _Wrapped()


class HookManager:
    """Central registry that groups hooks by event and builds pipelines.

    Hooks are :class:`MiddlewareHook` instances (or plain async callables
    auto-wrapped as middleware).  A :class:`HookPipeline` is built on
    demand for each lifecycle event.

    Usage::

        manager = HookManager()
        manager.register("before_llm", LoggingMiddleware(), name="log")
        manager.register("before_llm", auth_middleware, name="auth", priority=0)

        pipeline = manager.build_pipeline("before_llm")
        result = await pipeline.run(ctx, lambda c: llm.chat(c.input))
    """

    def __init__(self) -> None:
        self._registrations: dict[str, list[HookRegistration]] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(
        self,
        event: str,
        hook: MiddlewareHook | Callable[[HookContext], Coroutine[Any, Any, None]],
        *,
        name: str | None = None,
        priority: int = 100,
    ) -> HookRegistration:
        """Register *hook* for lifecycle *event*.

        *hook* may be a :class:`MiddlewareHook` instance or a plain async
        callable ``(ctx: HookContext) -> None`` which is auto-wrapped.

        Returns the :class:`HookRegistration` for later unregistration.
        """
        middleware = _as_middleware(hook)
        registration = HookRegistration(
            name=name or str(id(middleware)),
            event=event,
            hook=middleware,
            priority=priority,
        )
        self._registrations.setdefault(event, []).append(registration)
        self._registrations[event].sort(key=lambda r: r.priority)
        return registration

    def on(self, event: str):
        """Decorator to register a plain async hook function for *event*::

            @manager.on("after_llm")
            async def log_response(ctx: HookContext):
                print(ctx.output)
        """
        def decorator(fn):
            self.register(event, fn)
            return fn
        return decorator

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

    def get_hooks(self, event: str) -> list[MiddlewareHook]:
        """Return enabled hooks for *event* sorted by priority."""
        registrations = self._registrations.get(event, [])
        return [r.hook for r in registrations if r.enabled]

    def has_hooks(self, event: str) -> bool:
        """Return ``True`` if at least one enabled hook is registered."""
        return bool(self.get_hooks(event))

    def clear(self, event: str | None = None) -> None:
        """Remove hooks.  ``event=None`` clears all events."""
        if event is None:
            self._registrations.clear()
        else:
            self._registrations.pop(event, None)

    # ------------------------------------------------------------------
    # Pipeline building
    # ------------------------------------------------------------------

    def build_pipeline(self, event: str) -> HookPipeline:
        """Build a :class:`HookPipeline` for *event*.

        Hooks are added in registration order (sorted by priority).
        """
        pipeline = HookPipeline()
        for hook in self.get_hooks(event):
            pipeline.add(hook)
        return pipeline
