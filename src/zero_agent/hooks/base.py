from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Awaitable
from typing import Any, Protocol, runtime_checkable

from zero_agent.hooks.context import HookContext
from zero_agent.hooks.policies import HookErrorPolicy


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
    hook: MiddlewareHook
    priority: int = 100
    scope: str = "*"
    enabled: bool = True
    error_policy: HookErrorPolicy = HookErrorPolicy.FAIL_OPEN
