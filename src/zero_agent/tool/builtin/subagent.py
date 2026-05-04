from __future__ import annotations

from dataclasses import dataclass, field

from zero_agent.agent.react import ReActAgent
from zero_agent.hooks.registry import HookRegistry
from zero_agent.llm.base import BaseLLM
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.tool.base import BaseTool
from zero_agent.tool.registry import ToolRegistry


@dataclass
class Subagent:
    """Configuration for a sub-agent type.

    Each Subagent defines the system prompt, allowed tool names,
    and iteration limit for a specific sub-agent persona (e.g. "general",
    "explore").

    The ``allowed_tools`` field declares which tools from the parent agent's
    :class:`ToolRegistry` are available to the sub-agent.  The actual tool
    instances are resolved at execution time by filtering the parent's
    registry by name.
    """

    name: str
    description: str
    system_prompt: str
    allowed_tools: list[str] = field(default_factory=list)
    max_iterations: int | None = None

    def __post_init__(self) -> None:
        if not all(isinstance(n, str) for n in self.allowed_tools):
            raise TypeError("allowed_tools must contain only strings")


GENERAL_SUBAGENT = Subagent(
    name="general",
    description="General-purpose sub-agent for complex multi-step tasks.",
    system_prompt=(
        "You are a sub-agent. Complete the assigned task and return the final result directly. "
        "Do not engage in conversation or ask follow-up questions."
    ),
    allowed_tools=["calculator", "bash", "read_file", "write_file", "edit_file", "todowrite"],
)

EXPLORE_SUBAGENT = Subagent(
    name="explore",
    description="Exploration sub-agent specialized in searching and reading codebases.",
    system_prompt=(
        "You are an exploration sub-agent specialized in searching and reading codebases. "
        "Search through files, read code, and return your findings. Do not modify any files."
    ),
    allowed_tools=["bash", "read_file"],
)

class SubagentRegistry:
    """Registry for managing sub-agent configurations by name."""

    def __init__(self) -> None:
        self._subagents: dict[str, Subagent] = {}

    @classmethod
    def with_defaults(cls) -> SubagentRegistry:
        registry = cls()
        registry.register(GENERAL_SUBAGENT)
        registry.register(EXPLORE_SUBAGENT)
        return registry

    def register(self, subagent: Subagent) -> None:
        """Register a sub-agent configuration. Overwrites if the same name exists."""
        self._subagents[subagent.name] = subagent

    def get(self, name: str) -> Subagent:
        """Return a sub-agent configuration by name. Raises KeyError if not found."""
        return self._subagents[name]

    def names(self) -> list[str]:
        """Return a sorted list of registered sub-agent names."""
        return sorted(self._subagents)

    def get_index(self) -> str | None:
        """Format registered subagents for system prompt display."""
        if not self._subagents:
            return None
        lines = [
            f"- {s.name}: {s.description}"
            for s in sorted(self._subagents.values(), key=lambda x: x.name)
        ]
        return "Available sub-agent types:\n" + "\n".join(lines)

    def __contains__(self, name: str) -> bool:
        return name in self._subagents

    def __len__(self) -> int:
        return len(self._subagents)

    def __iter__(self):
        return iter(self._subagents.values())


class SubagentTool(BaseTool):
    """Tool that spawns a sub-agent to handle complex, multi-step tasks autonomously.

    The sub-agent has its own independent ReAct loop and message history.
    Each invocation creates a fresh conversation context that is discarded
    after completion — only the final text result is returned to the caller.

    By default, the sub-agent inherits the parent agent's LLM and hooks.
    Sub-agent configuration (system prompt, tools, max_iterations) is
    managed by :class:`Subagent` instances in a :class:`SubagentRegistry`.
    """

    name = "task"
    description = (
        "Launch a sub-agent to handle complex, multi-step tasks autonomously. "
        "Use this when a task requires exploration, reasoning, or multiple tool "
        "calls that would clutter the main conversation. The sub-agent has its own "
        "independent loop and returns only the final result."
    )
    parameters = {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The task for the sub-agent to complete.",
            },
            "subagent_type": {
                "type": "string",
                "description": "Type of sub-agent to use (default: 'general').",
            },
        },
        "required": ["prompt"],
    }

    def __init__(
        self,
        *,
        llm: BaseLLM | None = None,
        subagents: SubagentRegistry | None = None,
    ) -> None:
        # Copy to avoid mutating the caller's registry, then always
        # ensure the built-in "general" and "explore" types are present.
        self._subagents = SubagentRegistry()
        for sub in (subagents or SubagentRegistry.with_defaults()):
            self._subagents.register(sub)
        if "general" not in self._subagents:
            self._subagents.register(GENERAL_SUBAGENT)
        if "explore" not in self._subagents:
            self._subagents.register(EXPLORE_SUBAGENT)
        self._llm = llm
        self._hooks: HookRegistry | None = None
        self._parent_tools: ToolRegistry | None = None

    def _inject_context(
        self,
        llm: BaseLLM,
        hooks: HookRegistry | None,
        tools: ToolRegistry | None = None,
    ) -> None:
        """Inject parent agent context (called by ReActAgent on registration)."""
        if self._llm is None:
            self._llm = llm
        if self._hooks is None:
            self._hooks = hooks
        if self._parent_tools is None and tools is not None:
            self._parent_tools = tools

    def get_index(self) -> str | None:
        """Return a formatted list of registered subagent types for the system prompt."""
        return self._subagents.get_index()

    async def execute(self, *, prompt: str, subagent_type: str = "general") -> str:
        try:
            sub = self._subagents.get(subagent_type)
        except KeyError:
            available = ", ".join(self._subagents.names())
            return f"Error: unknown subagent type '{subagent_type}'. Available: {available}"

        if self._llm is None:
            return "Error: sub-agent has no LLM configured."

        # Build sub-agent toolset by filtering parent's tools by allowed names.
        sub_tools = ToolRegistry()
        if self._parent_tools is not None and sub.allowed_tools:
            for name in sub.allowed_tools:
                try:
                    tool = self._parent_tools.get(name)
                except KeyError:
                    continue
                if not isinstance(tool, SubagentTool):
                    sub_tools.register(tool)

        memory = ConversationMemory()
        agent = ReActAgent(
            llm=self._llm,
            tools=sub_tools,
            memory=memory,
            system_prompt=sub.system_prompt,
            max_iterations=sub.max_iterations,
            hooks=self._hooks,
        )
        try:
            return await agent.run(prompt)
        finally:
            await memory.clear()
