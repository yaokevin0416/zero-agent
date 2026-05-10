from __future__ import annotations

from zero_agent.hooks.base import HookRegistration, MiddlewareHook
from zero_agent.hooks.pipeline import HookPipeline
from zero_agent.hooks.policies import HookErrorPolicy
from zero_agent.hooks.scopes import match_scope


class HookManager:
    """Central registry that groups hooks by event and builds pipelines.

    Hooks are :class:`MiddlewareHook` instances.  A :class:`HookPipeline`
    is built on demand for each lifecycle event, with optional **scope**
    filtering.

    Usage::

        manager = HookManager()
        manager.register("on_llm_call", LoggingMiddleware(), name="log")
        manager.register(
            "on_llm_call", auth_mw, name="auth",
            priority=0, scope="llm:*", error_policy=HookErrorPolicy.FAIL_CLOSE,
        )

        pipeline = manager.build_pipeline("on_llm_call", scope="llm:gpt-4")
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

    def build_pipeline(
        self, event: str, *, scope: str | None = None
    ) -> HookPipeline:
        """Build a :class:`HookPipeline` for *event*.

        When *scope* is given, hooks are filtered to those whose ``scope``
        pattern matches *scope*.

        Hooks are added in priority order with per-registration
        :class:`HookErrorPolicy`.
        """
        pipeline = HookPipeline()
        for reg in self.get_registrations(event, scope=scope):
            pipeline.add(reg.hook, error_policy=reg.error_policy)
        return pipeline
