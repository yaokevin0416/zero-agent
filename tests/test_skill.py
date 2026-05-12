from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from zero_agent.agent.react import ReActAgent
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMEventType, LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.skill.base import Skill, SkillLoader
from zero_agent.skill.registry import SkillRegistry, _deduplicate_dirs, _resolve_paths
from zero_agent.skill.tool import SkillTool
from zero_agent.tool.registry import ToolRegistry


def _write_skill_file(dir_path: Path, name: str, description: str, content: str) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    body = f'---\nname: {name}\ndescription: {description}\n---\n{content}'
    file_path = dir_path / f"{name}.md"
    file_path.write_text(body, encoding="utf-8")
    return file_path


# ------------------------------------------------------------------
# SkillLoader
# ------------------------------------------------------------------


class TestSkillLoader:
    def test_discover_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = SkillLoader(skill_dirs=[(tmpdir, "custom")])
            skills = loader.discover()
            assert skills == []

    def test_discover_with_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_skill_file(
                Path(tmpdir), "test-skill", "A test skill", "Test content."
            )
            loader = SkillLoader(skill_dirs=[(tmpdir, "custom")])
            skills = loader.discover()
            assert len(skills) == 1
            assert skills[0].name == "test-skill"
            assert skills[0].description == "A test skill"
            assert skills[0].content == "Test content."
            assert skills[0].scope == "custom"

    def test_parse_valid_frontmatter(self, tmp_path: Path) -> None:
        _write_skill_file(tmp_path, "my-skill", "Does things", "Instructions here.")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "project")])
        skills = loader.discover()
        assert len(skills) == 1
        s = skills[0]
        assert s.name == "my-skill"
        assert s.description == "Does things"
        assert s.content == "Instructions here."
        assert s.scope == "project"

    def test_parse_missing_name(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\ndescription: No name\n---\nBody")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []

    def test_parse_missing_description(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\nname: no-desc\n---\nBody")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []

    def test_parse_missing_body(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\nname: empty\ndescription: No body\n---\n")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []

    def test_parse_not_dict_frontmatter(self, tmp_path: Path) -> None:
        file_path = tmp_path / "bad.md"
        file_path.write_text("---\njust a string\n---\nBody")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []

    def test_parse_no_frontmatter(self, tmp_path: Path) -> None:
        file_path = tmp_path / "plain.md"
        file_path.write_text("# Just markdown\nNo frontmatter.")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []

    def test_priority_project_over_user(self, tmp_path: Path) -> None:
        """Project skill with same name overrides user skill due to order."""
        project_dir = tmp_path / "project"
        user_dir = tmp_path / "user"
        _write_skill_file(project_dir, "same-name", "Project version", "Project body.")
        _write_skill_file(user_dir, "same-name", "User version", "User body.")
        loader = SkillLoader(skill_dirs=[
            (str(project_dir), "project"),
            (str(user_dir), "user"),
        ])
        skills = loader.discover()
        assert len(skills) == 1
        assert skills[0].content == "Project body."
        assert skills[0].scope == "project"

    def test_priority_custom_over_user(self, tmp_path: Path) -> None:
        """Custom skill with same name overrides user skill due to order."""
        custom_dir = tmp_path / "custom"
        user_dir = tmp_path / "user"
        _write_skill_file(custom_dir, "same-name", "Custom version", "Custom body.")
        _write_skill_file(user_dir, "same-name", "User version", "User body.")
        loader = SkillLoader(skill_dirs=[
            (str(custom_dir), "custom"),
            (str(user_dir), "user"),
        ])
        skills = loader.discover()
        assert len(skills) == 1
        assert skills[0].content == "Custom body."
        assert skills[0].scope == "custom"

    def test_scope_labels_applied(self, tmp_path: Path) -> None:
        """Each skill gets the scope of its source directory."""
        d1 = tmp_path / "d1"
        d2 = tmp_path / "d2"
        d3 = tmp_path / "d3"
        _write_skill_file(d1, "a", "Alpha", "A.")
        _write_skill_file(d2, "b", "Beta", "B.")
        _write_skill_file(d3, "c", "Gamma", "C.")
        loader = SkillLoader(skill_dirs=[
            (str(d1), "project"),
            (str(d2), "user"),
            (str(d3), "custom"),
        ])
        skills = {s.name: s for s in loader.discover()}
        assert skills["a"].scope == "project"
        assert skills["b"].scope == "user"
        assert skills["c"].scope == "custom"

    def test_non_md_files_ignored(self, tmp_path: Path) -> None:
        file_path = tmp_path / "skill.txt"
        file_path.write_text("---\nname: txt-skill\ndescription: A skill\n---\nBody")
        loader = SkillLoader(skill_dirs=[(str(tmp_path), "custom")])
        assert loader.discover() == []


# ------------------------------------------------------------------
# SkillRegistry
# ------------------------------------------------------------------


class TestSkillRegistry:
    def test_empty_registry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = SkillRegistry(skill_dirs=[tmpdir])
            assert len(reg) == 0
            assert reg.get_index() is None
            assert reg.get_names() == []

    def test_get_index_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "alpha", "Alpha desc", "Alpha body.")
            _write_skill_file(dir_path, "beta", "Beta desc", "Beta body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            index = reg.get_index()
            assert index is not None
            assert "Available skills:" in index
            assert "- alpha: Alpha desc" in index
            assert "- beta: Beta desc" in index
            assert "skill tool" in index.lower()

    def test_get(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "test", "Test desc", "Test body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            skill = reg.get("test")
            assert skill is not None
            assert skill.name == "test"
            assert skill.content == "Test body."

    def test_get_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = SkillRegistry(skill_dirs=[tmpdir])
            assert reg.get("nonexistent") is None

    def test_contains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "test", "Test desc", "Test body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            assert "test" in reg
            assert "missing" not in reg

    def test_refresh_detects_new_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            reg = SkillRegistry(skill_dirs=[tmpdir])
            assert len(reg) == 0
            _write_skill_file(dir_path, "fresh", "Fresh desc", "Fresh body.")
            reg.refresh()
            assert len(reg) == 1
            assert "fresh" in reg

    def test_get_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "one", "One desc", "One body.")
            _write_skill_file(dir_path, "two", "Two desc", "Two body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            names = reg.get_names()
            assert len(names) == 2
            assert "one" in names
            assert "two" in names

    def test_constructor_custom_dirs_get_custom_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "test", "Test desc", "Test body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            skill = reg.get("test")
            assert skill is not None
            assert skill.scope == "custom"

    def test_default_dirs_scopes(self) -> None:
        """default_dirs returns project and user scopes only."""
        dirs = SkillRegistry.default_dirs("/tmp/work")
        assert len(dirs) == 2
        assert dirs[0] == ("/tmp/work/.zero/skills", "project")
        assert dirs[1][0].endswith(".zero/skills")
        assert dirs[1][1] == "user"

    def test_custom_overrides_project(self, tmp_path: Path) -> None:
        """Custom constructor dir has highest priority, overriding project."""
        custom_dir = tmp_path / "custom"
        project_dir = tmp_path / "project"
        _write_skill_file(custom_dir, "conflict", "Custom version", "Custom body.")
        _write_skill_file(project_dir, "conflict", "Project version", "Project body.")
        reg = SkillRegistry(skill_dirs=[str(custom_dir)])
        # Patch in the project dir — we can't use default_dirs normally in tests
        # so test via SkillLoader directly to verify the ordering.
        loader = SkillLoader(skill_dirs=[
            (str(custom_dir), "custom"),
            (str(project_dir), "project"),
        ])
        skills = loader.discover()
        conflict = [s for s in skills if s.name == "conflict"]
        assert len(conflict) == 1
        assert conflict[0].scope == "custom"
        assert conflict[0].content == "Custom body."

    def test_project_and_user_always_loaded(self, tmp_path: Path) -> None:
        """Project + user dirs are scanned even when custom dirs are provided.
        
        Verifies via SkillLoader ordering that all three scopes produce skills."""
        custom_dir = tmp_path / "custom"
        project_dir = tmp_path / "project"
        user_dir = tmp_path / "user"
        _write_skill_file(custom_dir, "c", "Custom", "C.")
        _write_skill_file(project_dir, "p", "Project", "P.")
        _write_skill_file(user_dir, "u", "User", "U.")
        loader = SkillLoader(skill_dirs=[
            (str(custom_dir), "custom"),
            (str(project_dir), "project"),
            (str(user_dir), "user"),
        ])
        skills = {s.name: s for s in loader.discover()}
        assert len(skills) == 3
        assert skills["c"].scope == "custom"
        assert skills["p"].scope == "project"
        assert skills["u"].scope == "user"


class TestDedup:
    def test_custom_shadowing_project_dir_skipped(self, tmp_path: Path) -> None:
        """A custom dir that resolves to the project dir is not treated as custom."""
        project_dir = tmp_path / ".zero" / "skills"
        user_dir = tmp_path / "user"
        _write_skill_file(project_dir, "test", "Project skill", "Project content.")

        dirs = [
            (str(project_dir), "custom"),   # same as project — should be skipped
            (str(project_dir), "project"),
            (str(user_dir), "user"),
        ]
        base = _resolve_paths([(str(project_dir), "project"), (str(user_dir), "user")])
        result = _deduplicate_dirs(dirs, base)
        # project_dir appears once with "project" scope
        project_entries = [(d, s) for d, s in result if str(Path(d).resolve()) == str(project_dir.resolve())]
        assert len(project_entries) == 1
        assert project_entries[0][1] == "project"

    def test_custom_shadowing_user_dir_skipped(self, tmp_path: Path) -> None:
        """A custom dir that resolves to the user dir is not treated as custom."""
        project_dir = tmp_path / "project"
        user_dir = tmp_path / ".zero" / "skills"
        _write_skill_file(user_dir, "test", "User skill", "User content.")

        dirs = [
            (str(user_dir), "custom"),     # same as user — should be skipped
            (str(project_dir), "project"),
            (str(user_dir), "user"),
        ]
        base = _resolve_paths([(str(project_dir), "project"), (str(user_dir), "user")])
        result = _deduplicate_dirs(dirs, base)
        user_entries = [(d, s) for d, s in result if str(Path(d).resolve()) == str(user_dir.resolve())]
        assert len(user_entries) == 1
        assert user_entries[0][1] == "user"

    def test_duplicate_paths_keep_first(self) -> None:
        """When the same path appears multiple times, only the first is kept."""
        base = _resolve_paths([])
        result = _deduplicate_dirs(
            [
                ("/first/path", "custom"),
                ("/first/path", "project"),
            ],
            base,
        )
        assert len(result) == 1
        assert result[0] == ("/first/path", "custom")

    def test_all_distinct_kept(self) -> None:
        """Distinct paths with different scopes are all kept."""
        base = _resolve_paths([])
        result = _deduplicate_dirs(
            [
                ("/custom/alpha", "custom"),
                ("/project/beta", "project"),
                ("/user/gamma", "user"),
            ],
            base,
        )
        assert len(result) == 3
        assert result == [
            ("/custom/alpha", "custom"),
            ("/project/beta", "project"),
            ("/user/gamma", "user"),
        ]


# ------------------------------------------------------------------
# SkillTool
# ------------------------------------------------------------------


class TestSkillTool:
    def test_tool_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = SkillRegistry(skill_dirs=[tmpdir])
            tool = SkillTool(reg)
            assert tool.name == "skill"
            assert "Load a skill" in tool.description
            assert tool.parameters["required"] == ["skill"]

    @pytest.mark.asyncio
    async def test_execute_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "tdd", "TDD workflow", "Write tests first.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            tool = SkillTool(reg)
            result = await tool.execute(skill="tdd")
            assert "## Skill: tdd" in result
            assert "Write tests first." in result
            assert "TDD workflow" in result

    @pytest.mark.asyncio
    async def test_execute_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "available", "Available skill", "Body.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            tool = SkillTool(reg)
            result = await tool.execute(skill="missing")
            assert "not found" in result
            assert "available" in result

    def test_to_definition(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = SkillRegistry(skill_dirs=[tmpdir])
            tool = SkillTool(reg)
            defn = tool.to_definition()
            assert defn["type"] == "function"
            assert defn["function"]["name"] == "skill"


# ------------------------------------------------------------------
# Agent integration
# ------------------------------------------------------------------


class MockLLM(BaseLLM):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._call_index = 0

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        resp = self._responses[self._call_index]
        self._call_index += 1
        return resp

    async def chat_stream(self, messages: list[Message], *, tools: list[ToolDefinition] | None = None) -> AsyncIterator[LLMResponse]:
        resp = await self.chat(messages, tools=tools)
        if resp.tool_calls:
            resp.event_type = LLMEventType.TOOL_CALL_END
        elif resp.reasoning_content:
            resp.event_type = LLMEventType.REASONING_CHUNK
        elif resp.content:
            resp.event_type = LLMEventType.CONTENT_CHUNK
        yield resp

    async def get_context_window(self) -> int:
        return 128000
    @pytest.mark.asyncio
    async def test_skill_index_in_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "example", "Example skill", "Example content.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            llm = MockLLM([LLMResponse(content="Done.", finish_reason="stop")])
            agent = ReActAgent(llm=llm, skill_registry=reg)
            assert "Available skills:" in agent.system_prompt
            assert "- example: Example skill" in agent.system_prompt
            assert "skill" in agent.tools

    @pytest.mark.asyncio
    async def test_skill_tool_registered(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "test", "Test skill", "Test content.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            llm = MockLLM([LLMResponse(content="Done.", finish_reason="stop")])
            agent = ReActAgent(llm=llm, skill_registry=reg)
            assert "skill" in agent.tools

    @pytest.mark.asyncio
    async def test_skill_tool_call_in_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir)
            _write_skill_file(dir_path, "tdd", "TDD workflow", "Write tests first.")
            reg = SkillRegistry(skill_dirs=[tmpdir])
            llm = MockLLM([
                LLMResponse(
                    content=None,
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="skill",
                            arguments='{"skill": "tdd"}',
                        )
                    ],
                    finish_reason="tool_calls",
                ),
                LLMResponse(content="I will use TDD.", finish_reason="stop"),
            ])
            agent = ReActAgent(llm=llm, skill_registry=reg)
            result = await agent.run("write tests")
            assert result == "I will use TDD."
            history = await agent.memory.get()
            tool_msgs = [m for m in history if m.role == "tool"]
            assert len(tool_msgs) == 1
            assert "Write tests first." in tool_msgs[0].content

    @pytest.mark.asyncio
    async def test_no_skills_no_index(self) -> None:
        llm = MockLLM([LLMResponse(content="OK.", finish_reason="stop")])
        agent = ReActAgent(llm=llm)
        assert "Available skills:" not in agent.system_prompt
        assert "skill" not in agent.tools

    @pytest.mark.asyncio
    async def test_empty_skill_registry_no_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reg = SkillRegistry(skill_dirs=[tmpdir])
            llm = MockLLM([LLMResponse(content="OK.", finish_reason="stop")])
            agent = ReActAgent(llm=llm, skill_registry=reg)
            assert "Available skills:" not in agent.system_prompt
            assert "skill" not in agent.tools
