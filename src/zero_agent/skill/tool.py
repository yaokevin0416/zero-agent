from __future__ import annotations

from zero_agent.skill.registry import SkillRegistry
from zero_agent.tool.base import BaseTool


class SkillTool(BaseTool):
    """Tool that loads a skill's full instructions on demand.

    This implements progressive disclosure: the LLM sees only skill names
    and one-line descriptions in the system prompt and calls this tool to
    retrieve the full content when a skill is relevant.
    """

    name = "skill"
    description = (
        "Load a skill's full instructions.  Use this when a skill listed in "
        "Available skills is relevant to the current task.  The skill content "
        "will be appended to the conversation."
    )
    parameters = {
        "type": "object",
        "properties": {
            "skill": {
                "type": "string",
                "description": "Name of the skill to load (e.g. 'tdd-workflow').",
            }
        },
        "required": ["skill"],
        "additionalProperties": False,
    }

    def __init__(self, registry: SkillRegistry) -> None:
        self._registry = registry

    async def execute(self, *, skill: str) -> str:
        found = self._registry.get(skill)
        if found is None:
            available = ", ".join(self._registry.get_names()) or "(none)"
            return (
                f"Skill '{skill}' not found. Available skills: {available}"
            )
        return (
            f"## Skill: {found.name}\n"
            f"### Description\n{found.description}\n\n"
            f"### Instructions\n{found.content}"
        )
