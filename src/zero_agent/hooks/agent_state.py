from __future__ import annotations

from dataclasses import dataclass, field

from zero_agent.llm.types import Message


@dataclass
class AgentState:
    """Mutable snapshot of the agent's runtime state.

    Passed through :class:`HookContext.agent_state` so every
    middleware hook has complete visibility into the current run.
    """

    system_prompt: str
    prompt: str
    agent_id: str
    messages: list[Message] = field(default_factory=list)
