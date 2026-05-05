from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from zero_agent.agent.subagent import Scope, SubAgent


@dataclass
class SubAgentLoader:
    """Discovers and loads subagent configs from a list of (directory, scope) pairs.

    Each entry is a ``(dir_path, scope)`` tuple.  Directories are searched
    in order.  If an agent with the same name exists in multiple directories,
    the first one found wins.
    """

    agent_dirs: list[tuple[str, Scope]] = field(default_factory=list)

    @staticmethod
    def _parse_frontmatter(path: Path) -> SubAgent | None:
        """Parse a markdown file with YAML frontmatter into a SubAgent.

        Frontmatter fields:
            name (required), description (required), tools (optional list).
        Body is used as ``system_prompt`` (optional).

        Returns ``None`` if the file is invalid or missing required fields.
        """
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

        if not text.startswith("---"):
            return None

        parts = text.split("---", 2)
        if len(parts) < 3:
            return None

        frontmatter_str = parts[1].strip()
        body = parts[2].strip()

        try:
            metadata = yaml.safe_load(frontmatter_str)
        except yaml.YAMLError:
            return None

        if not isinstance(metadata, dict):
            return None

        name = metadata.get("name", "").strip()
        description = metadata.get("description", "").strip()

        if not name or not description:
            return None

        tool_set: set[str] | None = None
        if "tools" in metadata:
            tools = metadata["tools"]
            if tools is None:
                tool_set = set()
            elif isinstance(tools, list):
                tool_set = set(tools)
            else:
                return None

        return SubAgent(
            name=name,
            description=description,
            system_prompt=body if body else None,
            tools=tool_set,
            scope="custom",  # placeholder, set by caller
        )

    def discover(self) -> dict[str, SubAgent]:
        """Scan all directories recursively for ``.md`` files and return loaded agents.

        Duplicate names are resolved on a first-match-wins basis.
        The ``scope`` field is set from the directory's scope label.
        """
        seen: dict[str, SubAgent] = {}

        for dir_path_str, scope in self.agent_dirs:
            dir_path = Path(dir_path_str).expanduser().resolve()
            if not dir_path.is_dir():
                continue

            for md_file in sorted(dir_path.rglob("*.md")):
                agent = self._parse_frontmatter(md_file)
                if agent is None:
                    continue
                if agent.name in seen:
                    continue
                agent.scope = scope
                seen[agent.name] = agent

        return seen
