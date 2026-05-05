from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from zero_agent.agent.loader import SubAgentLoader
from zero_agent.agent.registry import AgentRegistry, _deduplicate_dirs, _resolve_paths
from zero_agent.agent.task import TaskTool
from zero_agent.tool.base import BaseTool
from zero_agent.tool.registry import ToolRegistry


def _write_agent_file(
    dir_path: Path,
    name: str,
    description: str,
    body: str = "",
    tools: list[str] | None = None,
) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    lines = [f"---", f"name: {name}", f"description: {description}"]
    if tools is not None:
        lines.append("tools:")
        for t in tools:
            lines.append(f"  - {t}")
    lines.append("---")
    if body:
        lines.append(body)
    file_path = dir_path / f"{name}.md"
    file_path.write_text("\n".join(lines), encoding="utf-8")
    return file_path


# ------------------------------------------------------------------
# SubAgentLoader
# ------------------------------------------------------------------


class TestSubAgentLoader:
    def test_discover_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = SubAgentLoader(agent_dirs=[(tmpdir, "custom")])
            agents = loader.discover()
            assert agents == {}

    def test_discover_with_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(
                Path(tmpdir), "test-agent", "A test agent", "System prompt here."
            )
            loader = SubAgentLoader(agent_dirs=[(tmpdir, "custom")])
            agents = loader.discover()
            assert len(agents) == 1
            agent = agents["test-agent"]
            assert agent.name == "test-agent"
            assert agent.description == "A test agent"
            assert agent.system_prompt == "System prompt here."
            assert agent.scope == "custom"

    def test_parse_with_tools(self, tmp_path: Path) -> None:
        _write_agent_file(tmp_path, "tool-agent", "Uses tools", "Prompt.", tools=["read_file", "bash"])
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "project")])
        agents = loader.discover()
        assert len(agents) == 1
        assert agents["tool-agent"].tools == {"read_file", "bash"}
        assert agents["tool-agent"].scope == "project"

    def test_parse_without_tools(self, tmp_path: Path) -> None:
        _write_agent_file(tmp_path, "all-tools", "All tools", "Prompt.")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        agents = loader.discover()
        assert len(agents) == 1
        assert agents["all-tools"].tools is None

    def test_parse_empty_tools_list(self, tmp_path: Path) -> None:
        _write_agent_file(tmp_path, "empty-tools", "Empty tools", "Prompt.", tools=[])
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        agents = loader.discover()
        assert len(agents) == 1
        assert agents["empty-tools"].tools == set()

    def test_parse_missing_name(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\ndescription: No name\n---\nBody")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_parse_missing_description(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\nname: no-desc\n---\nBody")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_parse_no_body(self, tmp_path: Path) -> None:
        _write_agent_file(tmp_path, "no-body", "No body agent")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        agents = loader.discover()
        assert len(agents) == 1
        assert agents["no-body"].system_prompt is None

    def test_parse_not_dict_frontmatter(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\n- list\n- not\n- dict\n---\nBody")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_parse_no_frontmatter(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("Just plain text, no frontmatter.")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_parse_invalid_tools_not_list(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\nname: bad-tools\ndescription: Bad tools\ntools: string_not_list\n---\nBody")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_priority_custom_over_user(self) -> None:
        with tempfile.TemporaryDirectory() as custom_tmp, tempfile.TemporaryDirectory() as user_tmp:
            _write_agent_file(Path(custom_tmp), "shared", "Custom version", "Custom body.")
            _write_agent_file(Path(user_tmp), "shared", "User version", "User body.")

            loader = SubAgentLoader(agent_dirs=[(custom_tmp, "custom"), (user_tmp, "user")])
            agents = loader.discover()
            assert len(agents) == 1
            assert agents["shared"].description == "Custom version"

    def test_scope_labels_applied(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            _write_agent_file(Path(d1), "a", "Agent A", "A body.")
            _write_agent_file(Path(d2), "b", "Agent B", "B body.")

            loader = SubAgentLoader(agent_dirs=[(d1, "project"), (d2, "user")])
            agents = loader.discover()
            assert agents["a"].scope == "project"
            assert agents["b"].scope == "user"

    def test_non_md_files_ignored(self, tmp_path: Path) -> None:
        file_path = tmp_path / "not_md.yaml"
        file_path.write_text("name: test\ndescription: Test\n")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}

    def test_invalid_yaml_frontmatter(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\n: invalid yaml\n---\nBody")
        loader = SubAgentLoader(agent_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == {}


# ------------------------------------------------------------------
# AgentRegistry
# ------------------------------------------------------------------


class TestAgentRegistry:
    def test_empty_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = AgentRegistry(agent_dirs=[tmpdir])
            assert len(reg) == 0

    def test_get_all(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(Path(tmpdir), "one", "One desc", "One body.")
            reg = AgentRegistry(agent_dirs=[tmpdir])
            agents = reg.get_all()
            assert len(agents) == 1
            assert agents["one"].description == "One desc"

    def test_get(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(Path(tmpdir), "one", "One desc", "One body.")
            reg = AgentRegistry(agent_dirs=[tmpdir])
            assert reg.get("one") is not None
            assert reg.get("one").description == "One desc"

    def test_get_missing(self) -> None:
        reg = AgentRegistry(agent_dirs=[])
        assert reg.get("nonexistent") is None

    def test_contains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(Path(tmpdir), "one", "One desc", "One body.")
            reg = AgentRegistry(agent_dirs=[tmpdir])
            assert "one" in reg
            assert "two" not in reg

    def test_get_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(Path(tmpdir), "one", "One desc", "One body.")
            _write_agent_file(Path(tmpdir), "two", "Two desc", "Two body.")
            reg = AgentRegistry(agent_dirs=[tmpdir])
            assert set(reg.get_names()) == {"one", "two"}


# ------------------------------------------------------------------
# Deduplication
# ------------------------------------------------------------------


class TestDedup:
    def test_custom_shadowing_project_dir_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            resolved = str(Path(tmpdir).resolve())
            base_paths = _resolve_paths([(tmpdir, "project")])
            dirs = _deduplicate_dirs(
                [(tmpdir, "custom"), (tmpdir, "project")],
                base_paths,
            )
            assert len(dirs) == 1
            assert dirs[0][1] == "project"

    def test_duplicate_paths_keep_first(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            base_paths = _resolve_paths([(d2, "user")])
            dirs = _deduplicate_dirs(
                [(d1, "custom"), (d1, "project")],
                base_paths,
            )
            assert len(dirs) == 1
            assert dirs[0][1] == "custom"

    def test_all_distinct_kept(self) -> None:
        with (
            tempfile.TemporaryDirectory() as d1,
            tempfile.TemporaryDirectory() as d2,
            tempfile.TemporaryDirectory() as d3,
        ):
            base_paths = _resolve_paths([(d3, "user")])
            dirs = _deduplicate_dirs(
                [(d1, "custom"), (d2, "project"), (d3, "user")],
                base_paths,
            )
            assert len(dirs) == 3


# ------------------------------------------------------------------
# TaskTool integration with AgentRegistry
# ------------------------------------------------------------------


class DummyTool(BaseTool):
    name = "dummy"
    description = "A dummy tool."
    parameters = {"type": "object", "properties": {}, "required": []}

    async def execute(self) -> str:
        return "dummy result"


class TestTaskToolRegistryIntegration:
    @pytest.mark.asyncio
    async def test_file_agents_merge_with_builtins(self) -> None:
        """File-based agents augment builtins; duplicate names get file version."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a custom "explore" that overrides the builtin
            _write_agent_file(
                Path(tmpdir),
                "explore",
                "Custom explore agent",
                "Custom prompt.",
                tools=["dummy"],
            )
            # Add a new agent
            _write_agent_file(
                Path(tmpdir),
                "custom-agent",
                "A custom agent",
                "Custom prompt.",
            )

            tools = ToolRegistry()
            tools.register(DummyTool())

            task_tool = TaskTool(
                llm=None,  # type: ignore[arg-type]
                tool_registry=tools,
                agent_dirs=[tmpdir],
            )

            # Should have builtins (general) + file agents (explore, custom-agent)
            assert "general" in task_tool._subagents
            assert "explore" in task_tool._subagents
            assert "custom-agent" in task_tool._subagents
            # File-based "explore" overrides builtin
            assert task_tool._subagents["explore"].description == "Custom explore agent"
            assert task_tool._subagents["explore"].tools == {"dummy"}

    @pytest.mark.asyncio
    async def test_file_overrides_builtin(self) -> None:
        """File-based agents override builtins with the same name."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(
                Path(tmpdir),
                "general",
                "File general override",
                "File prompt.",
            )

            tools = ToolRegistry()
            task_tool = TaskTool(
                llm=None,  # type: ignore[arg-type]
                tool_registry=tools,
                agent_dirs=[tmpdir],
            )

            assert task_tool._subagents["general"].description == "File general override"

    @pytest.mark.asyncio
    async def test_description_includes_file_agents(self) -> None:
        """Dynamic description includes agents loaded from files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_agent_file(
                Path(tmpdir),
                "my-agent",
                "My custom agent description.",
                "Prompt.",
            )

            tools = ToolRegistry()
            task_tool = TaskTool(
                llm=None,  # type: ignore[arg-type]
                tool_registry=tools,
                agent_dirs=[tmpdir],
            )

            assert "my-agent" in task_tool.description
            assert "My custom agent description" in task_tool.description
