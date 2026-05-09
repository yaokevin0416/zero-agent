from __future__ import annotations


class HookAbort(Exception):
    """Raise inside a middleware ``handle`` to cancel the pipeline.

    The ``reason`` string is used as a fallback result by the agent:

    * ``agent_start`` — returned as the final answer, ending the run.
    * ``before_llm`` — used as a synthetic LLM response content.
    * ``before_tool`` — used as the tool execution result string.

    Raising :class:`HookAbort` in an after-event pipeline (e.g. ``after_llm``,
    ``after_tool``, ``agent_end``, ``tool_error``) is logged as a warning and
    swallowed — after-events are observational only.
    """

    def __init__(self, reason: str = "") -> None:
        self.reason = reason
        super().__init__(reason)


class AgentInterrupted(HookAbort):
    """Raised by :class:`InterruptMiddleware` when the interrupt signal is set.

    Extends :class:`HookAbort` so the agent's existing abort-handling
    logic catches it.  The ``reason`` defaults to ``"Agent interrupted"``.
    """

    def __init__(self, reason: str = "Agent interrupted") -> None:
        super().__init__(reason)
