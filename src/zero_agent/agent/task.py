from __future__ import annotations

import logging
from uuid import uuid4

from zero_agent.agent.react import ReActAgent
from zero_agent.agent.subagent import BUILTIN_SUBAGENTS, SubAgent
from zero_agent.agent.registry import AgentRegistry
from zero_agent.llm.base import BaseLLM
from zero_agent.tool.base import BaseTool
from zero_agent.tool.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _build_description(subagents: dict[str, SubAgent]) -> str:
    """Build the dynamic task tool description listing available subagents."""
    lines = [
        "Launch a new agent to handle complex, multistep tasks autonomously.",
        "",
        "When using the Task tool, you must specify a subagent_type parameter to "
        "select which agent type to use.",
        "",
        "Available agent types and the tools they have access to:",
    ]
    for name, sa in subagents.items():
        lines.append(f"- {name}: {sa.description}")
    lines.append("")
    lines.extend(
        [
            "Usage notes:",
            "1. Launch multiple agents concurrently whenever possible, to maximize performance.",
            "2. When the agent is done, it will return a single message back to you. "
            "The result is not visible to the user. You should communicate the result "
            "to the user in your own words.",
            "3. Each agent invocation starts with a fresh context unless you provide "
            "task_id to resume a previous session.",
            "4. The agent's outputs should generally be trusted.",
        ]
    )
    return "\n".join(lines)


class TaskTool(BaseTool):
    """Tool that launches a subagent to handle a complex task autonomously.

    Subagents run a full ReAct loop with a tool set filtered by the
    subagent type's configuration.  Results include a ``task_id`` that can
    be used to resume the same session later.
    """

    name = "task"
    description = ""  # set dynamically in __init__
    parameters = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "A short (3-5 words) description of the task",
            },
            "prompt": {
                "type": "string",
                "description": "The task for the agent to perform",
            },
            "subagent_type": {
                "type": "string",
                "description": "The type of specialized agent to use for this task",
            },
            "task_id": {
                "type": "string",
                "description": (
                    "This should only be set if you mean to resume a previous "
                    "task (you can pass a prior task_id and the task will continue "
                    "the same subagent session as before instead of creating a fresh one)"
                ),
            },
            "command": {
                "type": "string",
                "description": "The command that triggered this task",
            },
        },
        "required": ["description", "prompt", "subagent_type"],
    }

    def __init__(
        self,
        llm: BaseLLM,
        tool_registry: ToolRegistry,
        agent_dirs: list[str] | None = None,
    ) -> None:
        self._llm = llm
        self._full_registry = tool_registry

        registry = AgentRegistry(agent_dirs=agent_dirs)
        file_agents = registry.get_all()
        self._subagents = {**BUILTIN_SUBAGENTS, **file_agents}
        self._sessions: dict[str, ReActAgent] = {}
        self.description = _build_description(self._subagents)

    def _lookup(self, name: str) -> SubAgent:
        """Look up a subagent config by name. Raises KeyError if unknown."""
        if name not in self._subagents:
            available = ", ".join(sorted(self._subagents))
            raise KeyError(
                f"Unknown agent type: '{name}'. Available: {available}"
            )
        return self._subagents[name]

    def _filter_tools(self, config: SubAgent) -> ToolRegistry:
        """Create a ToolRegistry with only the tools allowed by *config*.

        If ``config.tools`` is ``None``, all tools from the full registry
        are included.
        """
        if config.tools is None:
            filtered = ToolRegistry()
            for name in self._full_registry.keys():
                filtered.register(self._full_registry.get(name))
            return filtered

        filtered = ToolRegistry()
        for tool_name in config.tools:
            try:
                filtered.register(self._full_registry.get(tool_name))
            except KeyError:
                logger.warning(
                    "Subagent '%s' wants tool '%s' but it is not registered.",
                    config.name,
                    tool_name,
                )
        return filtered

    def _create_agent(
        self, config: SubAgent, tools: ToolRegistry
    ) -> ReActAgent:
        """Create a new ReActAgent for the subagent with no hooks."""
        return ReActAgent(
            llm=self._llm,
            tools=tools,
            system_prompt=config.system_prompt,
            hook_manager=None,
        )

    async def execute(
        self,
        *,
        description: str,
        prompt: str,
        subagent_type: str,
        task_id: str | None = None,
        command: str | None = None,
    ) -> str:
        if task_id is not None:
            agent = self._sessions.get(task_id)
            if agent is None:
                sessions = list(self._sessions)
                return (
                    f"Error: task_id '{task_id}' not found. "
                    f"Available sessions: {sessions}"
                )
        else:
            try:
                config = self._lookup(subagent_type)
            except KeyError as exc:
                return str(exc)
            filtered_tools = self._filter_tools(config)
            agent = self._create_agent(config, filtered_tools)
            task_id = uuid4().hex[:12]
            self._sessions[task_id] = agent

        try:
            result = await agent.run(prompt)
        except Exception as exc:
            return f"Error executing task: {exc}"

        return (
            f"task_id: {task_id} (for resuming to continue this task if needed)"
            f"\n\n<task_result>\n{result}\n</task_result>"
        )
