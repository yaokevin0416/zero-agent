from __future__ import annotations

from pathlib import Path

from zero_agent.config import settings
from zero_agent.skill.base import Scope, Skill, SkillLoader


class SkillRegistry:
    """Manages a collection of skills with lazy loading.

    Skills are discovered from three scope levels (in priority order):

    * **custom** — constructor ``skill_dirs`` and/or ``SKILL_DIRS`` env var
    * **project** — ``{working_dir}/.zero/skills`` (always loaded)
    * **user** — ``~/.zero/skills`` (always loaded)

    Project and user directories are **always** scanned regardless of
    whether custom directories are provided.  Custom directories have the
    highest priority and override project/user skills with the same name.
    """

    def __init__(
        self,
        skill_dirs: list[str] | None = None,
    ) -> None:
        base = self.default_dirs(settings.working_dir)
        base_paths = _resolve_paths(base)

        all_dirs: list[tuple[str, Scope]] = []

        # 1. Custom from constructor (highest priority)
        if skill_dirs:
            all_dirs.extend((d, "custom") for d in skill_dirs)

        # 2. Custom from SKILL_DIRS env var
        extra = settings.skill_dirs
        if extra:
            all_dirs.extend((d.strip(), "custom") for d in extra.split(":") if d.strip())

        # 3. Project and user (always loaded)
        all_dirs.extend(base)

        self._loader = SkillLoader(skill_dirs=_deduplicate_dirs(all_dirs, base_paths))
        self._skills: dict[str, Skill] = {}
        self.refresh()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Re-scan directories and rebuild the internal skills cache."""
        self._skills = {s.name: s for s in self._loader.discover()}

    def get(self, name: str) -> Skill | None:
        """Return a skill by name, or ``None`` if not found."""
        return self._skills.get(name)

    def get_names(self) -> list[str]:
        """Return the names of all available skills."""
        return list(self._skills.keys())

    def get_index(self) -> str | None:
        """Return a compact skill index for the system prompt.

        Returns ``None`` when no skills are registered.
        """
        if not self._skills:
            return None

        lines: list[str] = ["Available skills:"]
        for name in sorted(self._skills.keys()):
            skill = self._skills[name]
            lines.append(f"- {skill.name}: {skill.description}")
        lines.append(
            "Use the skill tool to load a skill's full instructions "
            "when it is relevant to the task."
        )
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._skills)

    def __contains__(self, name: str) -> bool:
        return name in self._skills

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def default_dirs(working_dir: str) -> list[tuple[str, Scope]]:
        """Build the baseline directory list (project + user).

        These are always loaded.  Custom directories from the constructor
        or ``SKILL_DIRS`` are prepended by the constructor.
        """
        return [
            (str(Path(working_dir) / ".zero" / "skills"), "project"),
            (str(Path.home() / ".zero" / "skills"), "user"),
        ]


def _resolve_paths(dirs: list[tuple[str, Scope]]) -> frozenset[str]:
    """Resolve all directory paths to absolute form."""
    return frozenset(
        str(Path(d).expanduser().resolve()) for d, _ in dirs
    )


def _deduplicate_dirs(
    dirs: list[tuple[str, Scope]],
    base_paths: frozenset[str],
) -> list[tuple[str, Scope]]:
    """Deduplicate directory entries, keeping the first occurrence.

    Custom-scope entries that resolve to a base (project/user) path are
    dropped — they are already covered at their proper scope.
    Duplicate paths keep the first occurrence (highest priority).
    """
    result: list[tuple[str, Scope]] = []
    seen: set[str] = set()

    for dir_path_str, scope in dirs:
        resolved = str(Path(dir_path_str).expanduser().resolve())

        # Drop custom entries that shadow a base directory
        if scope == "custom" and resolved in base_paths:
            continue

        if resolved not in seen:
            seen.add(resolved)
            result.append((dir_path_str, scope))

    return result
