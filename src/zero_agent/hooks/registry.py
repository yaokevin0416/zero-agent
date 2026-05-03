from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any, overload

from zero_agent.hooks.types import Context, EventType


class HookAbort(Exception):
    """Raise inside a 'before' hook to cancel the upcoming action.

    The ``reason`` string is used as a fallback result by the agent:

    * ``AGENT_START`` — returned as the final answer, ending the run.
    * ``LLM_BEFORE`` — used as a synthetic LLM response content.
    * ``TOOL_BEFORE`` — used as the tool execution result string.
    """

    def __init__(self, reason: str = "") -> None:
        self.reason = reason
        super().__init__(reason)


HookFn = Callable[[Context], Coroutine[Any, Any, None]]


class HookRegistry:
    """Central registry for event hooks.

    Hooks are async callables that receive a context object.  They are
    invoked in registration order.  A ``before`` hook may raise
    :class:`HookAbort` to cancel the action and skip remaining hooks.
    """

    def __init__(self) -> None:
        self._hooks: dict[EventType, list[HookFn]] = {}

    @overload
    def on(self, event: EventType, fn: HookFn) -> HookFn: ...

    @overload
    def on(self, event: EventType, fn: None = None) -> Callable[[HookFn], HookFn]: ...

    def on(self, event: EventType, fn: HookFn | None = None) -> HookFn | Callable[[HookFn], HookFn]:
        """Register a hook for *event*.

        Can be used as a direct call or as a decorator::

            # Direct call
            registry.on(EventType.TOOL_BEFORE, my_hook)

            # Decorator
            @registry.on(EventType.TOOL_BEFORE)
            async def my_hook(ctx): ...
        """
        def _register(fn_inner: HookFn) -> HookFn:
            self._hooks.setdefault(event, []).append(fn_inner)
            return fn_inner

        if fn is not None:
            return _register(fn)
        return _register

    def off(self, event: EventType, fn: HookFn) -> None:
        """Remove *fn* from *event*.  Silently ignores missing entries."""
        hooks = self._hooks.get(event)
        if hooks is not None:
            try:
                hooks.remove(fn)
            except ValueError:
                pass

    async def emit(self, event: EventType, ctx: Context) -> None:
        """Invoke all hooks registered for *event* in order.

        If any hook raises :class:`HookAbort` the remaining hooks are
        skipped and the exception is re-raised so the caller can handle it.
        """
        for fn in self._hooks.get(event, []):
            await fn(ctx)

    def has_hooks(self, event: EventType) -> bool:
        """Return ``True`` if at least one hook is registered for *event*."""
        return bool(self._hooks.get(event))

    def clear(self, event: EventType | None = None) -> None:
        """Remove hooks.  If *event* is ``None``, clear all events."""
        if event is None:
            self._hooks.clear()
        else:
            self._hooks.pop(event, None)