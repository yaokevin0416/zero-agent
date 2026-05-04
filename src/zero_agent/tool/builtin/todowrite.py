from __future__ import annotations

from zero_agent.tool.base import BaseTool

_STATUS_LABEL = {
    "pending": "[ ]",
    "in_progress": "[~]",
    "completed": "[x]",
    "cancelled": "[-]",
}


class TodoWriteTool(BaseTool):
    """Create and manage a structured task list for tracking progress.

    Each call replaces the full list. The tool returns the current list
    with counts grouped by status.
    """

    name = "todowrite"
    description = (
        "Create and manage a structured task list for the current session. "
        "Use proactively for complex multistep tasks (3+ distinct steps) or "
        "when the user provides multiple tasks. "
        "Update statuses to reflect real-time progress: only ONE task in_progress "
        "at a time, mark completed immediately after finishing, cancel irrelevant ones. "
        "Each call must include the complete todo list. "
        "Returns the current list with counts (completed, in_progress, pending, cancelled)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "The complete todo list with all tasks.",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {
                            "type": "string",
                            "description": "Brief description of the task",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed", "cancelled"],
                            "description": "Current status of the task",
                        },
                        "priority": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                            "description": "Priority level of the task",
                        },
                    },
                    "required": ["content", "status", "priority"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
    }

    def __init__(self) -> None:
        self._todos: list[dict] = []

    _VALID_STATUSES = {"pending", "in_progress", "completed", "cancelled"}
    _VALID_PRIORITIES = {"high", "medium", "low"}

    def _normalize(self, todos: list[dict]) -> list[dict]:
        """Strip extra keys and validate required fields."""
        result = []
        for i, t in enumerate(todos):
            for field in ("content", "status", "priority"):
                if field not in t:
                    raise ValueError(f"todo[{i}] missing required field '{field}'")
            if t["status"] not in self._VALID_STATUSES:
                raise ValueError(f"todo[{i}] invalid status '{t['status']}'")
            if t["priority"] not in self._VALID_PRIORITIES:
                raise ValueError(f"todo[{i}] invalid priority '{t['priority']}'")
            result.append({
                "content": t["content"],
                "status": t["status"],
                "priority": t["priority"],
            })
        return result

    def _format_list(self, todos: list[dict]) -> str:
        """Format the todo list for display."""
        if not todos:
            return "No tasks."
        lines = []
        for t in todos:
            label = _STATUS_LABEL.get(t["status"], "[?]")
            priority = t.get("priority", "medium")
            lines.append(f"  {label} [{priority}] {t['content']}")
        return "\n".join(lines)

    async def execute(self, *, todos: list[dict]) -> str:
        new_todos = self._normalize(todos)

        contents = [t["content"] for t in new_todos]
        seen: set[str] = set()
        dupes: set[str] = set()
        for c in contents:
            if c in seen:
                dupes.add(c)
            else:
                seen.add(c)
        if dupes:
            return f"Error: duplicate task content is not allowed: {', '.join(repr(d) for d in sorted(dupes))}"

        self._todos = new_todos

        counts = {"completed": 0, "in_progress": 0, "pending": 0, "cancelled": 0}
        for t in new_todos:
            counts[t["status"]] += 1
        count_line = ", ".join(f"{v} {k}" for k, v in counts.items() if v > 0)
        if count_line:
            return f"{count_line}:\n{self._format_list(new_todos)}"
        return "No tasks."
