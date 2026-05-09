from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HookContext:
    """Unified context passed through the hook pipeline.

    All lifecycle events use the same context type.  Event-specific data
    is carried via ``input`` / ``output`` and ``state``::

        Before-events:  ``ctx.input`` = payload (messages, tool args, ...)
                        Hooks can mutate ``ctx.input`` to influence the call.

        After-events:   ``ctx.output`` = result (LLM response, tool result, ...)
                        Hooks can mutate ``ctx.output`` to transform the result.
    """

    agent_id: str
    run_id: str
    event_name: str

    input: Any = None
    output: Any = None

    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    cancelled: bool = False
