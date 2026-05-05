from __future__ import annotations

from pathlib import Path

from zero_agent.agent.loader import SubAgentLoader
from zero_agent.agent.subagent import Scope, SubAgent
from zero_agent.config import settings


class AgentRegistry:
    """Manages file-based subagent discovery with three scope levels.

    Agents are discovered from three scope levels (in priority order):

    * **custom** — constructor ``agent_dirs`` and/or ``AGENT_DIRS`` env var
    * **project** — ``{working_dir}/.zero/agents`` (always loaded)
    * **user** — ``~/.zero/agents`` (always loaded)

    Project and user directories are **always** scanned regardless of
    whether custom directories are provided.  Custom directories have the
    highest priority and override project/user agents with the same name.
    """

    def __init__(
        self,
        agent_dirs: list[str] | None = None,
    ) -> None:
        base = self.default_dirs(settings.working_dir)
        base_paths = _resolve_paths(base)

        all_dirs: list[tuple[str, Scope]] = []

        # 1. Custom from constructor (highest priority)
        if agent_dirs:
            all_dirs.extend((d, "custom") for d in agent_dirs)

        # 2. Custom from AGENT_DIRS env var
        extra = settings.agent_dirs
        if extra:
            all_dirs.extend((d.strip(), "custom") for d in extra.split(":") if d.strip())

        # 3. Project and user (always loaded)
        all_dirs.extend(base)

        self._loader = SubAgentLoader(agent_dirs=_deduplicate_dirs(all_dirs, base_paths))
        self._agents: dict[str, SubAgent] = {}
        self.refresh()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        """Re-scan directories and rebuild the agents cache."""
        self._agents = self._loader.discover()

    def get(self, name: str) -> SubAgent | None:
        """Return an agent by name, or ``None`` if not found."""
        return self._agents.get(name)

    def get_names(self) -> list[str]:
        """Return the names of all available agents."""
        return list(self._agents.keys())

    def get_all(self) -> dict[str, SubAgent]:
        """Return all discovered agents as a dict keyed by name."""
        return dict(self._agents)

    def __len__(self) -> int:
        return len(self._agents)

    def __contains__(self, name: str) -> bool:
        return name in self._agents

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def default_dirs(working_dir: str) -> list[tuple[str, Scope]]:
        """Build the baseline directory list (project + user).

        These are always loaded.  Custom directories from the constructor
        or ``AGENT_DIRS`` are prepended by the constructor.
        """
        return [
            (str(Path(working_dir) / ".zero" / "agents"), "project"),
            (str(Path.home() / ".zero" / "agents"), "user"),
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
