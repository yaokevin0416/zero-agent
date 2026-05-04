from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

Scope = Literal["user", "project", "custom"]


@dataclass
class Skill:
    """A skill definition loaded from a skill file."""

    name: str
    description: str
    content: str
    source: Path
    scope: Scope


@dataclass
class SkillLoader:
    """Discovers and loads skills from a list of (directory, scope) pairs.

    Each entry is a ``(dir_path, scope)`` tuple.  Directories are searched
    in order.  If a skill with the same name exists in multiple directories,
    the first one found wins.
    """

    skill_dirs: list[tuple[str, Scope]] = field(default_factory=list)

    @staticmethod
    def _parse_frontmatter(path: Path) -> Skill | None:
        """Parse a markdown file with YAML frontmatter into a Skill.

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

        if not name or not description or not body:
            return None

        return Skill(
            name=name,
            description=description,
            content=body,
            source=path,
            scope="custom",  # will be adjusted by caller
        )

    def discover(self) -> list[Skill]:
        """Scan all directories recursively for ``.md`` files and return loaded skills.

        Subdirectories are walked recursively via :func:`pathlib.Path.rglob`.
        Duplicate names are resolved on a first-match-wins basis.
        The ``scope`` field is set from the directory's scope label.
        """
        seen: dict[str, Skill] = {}

        for dir_path_str, scope in self.skill_dirs:
            dir_path = Path(dir_path_str).expanduser().resolve()
            if not dir_path.is_dir():
                continue

            for md_file in sorted(dir_path.rglob("*.md")):
                skill = self._parse_frontmatter(md_file)
                if skill is None:
                    continue
                if skill.name in seen:
                    continue
                skill.scope = scope
                seen[skill.name] = skill

        return list(seen.values())
