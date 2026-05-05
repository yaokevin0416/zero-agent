from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Scope = Literal["user", "project", "custom"]


@dataclass
class SubAgent:
    """Configuration for a subagent that can be launched via the Task tool.

    A subagent runs a full ReAct loop with a restricted tool set and an
    optional custom system prompt.
    """

    name: str
    description: str
    system_prompt: str | None = None
    tools: set[str] | None = None  # allowed tool names (None = all tools)
    scope: Scope | None = None  # loaded from file-based discovery


BUILTIN_SUBAGENTS: dict[str, SubAgent] = {
    "general": SubAgent(
        name="general",
        description=(
            "General-purpose agent for researching complex questions and "
            "executing multi-step tasks. Use this agent to execute multiple "
            "units of work in parallel."
        ),
    ),
    "explore": SubAgent(
        name="explore",
        description=(
            "Fast agent specialized for exploring codebases. Use this when "
            "you need to quickly find files by patterns (eg. "
            '"src/components/**/*.tsx"), search code for keywords (eg. '
            '"API endpoints"), or answer questions about the codebase '
            '(eg. "how do API endpoints work?").'
        ),
        tools={"read_file", "bash"},
    ),
}
