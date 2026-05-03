from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from zero_agent.tool.builtin.bash_tool import BashTool


class TestBashToolNormal:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_simple_echo(self, bash_tool):
        result = await bash_tool.execute(command="echo hello")
        assert "Exit code: 0" in result
        assert "hello" in result

    @pytest.mark.asyncio
    async def test_command_with_exit_code(self, bash_tool):
        result = await bash_tool.execute(command="exit 42")
        assert "Exit code: 42" in result

    @pytest.mark.asyncio
    async def test_captures_stdout(self, bash_tool):
        result = await bash_tool.execute(command="echo foo && echo bar")
        assert "foo" in result
        assert "bar" in result

    @pytest.mark.asyncio
    async def test_captures_stderr(self, bash_tool):
        result = await bash_tool.execute(command="echo error >&2")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_empty_output(self, bash_tool):
        result = await bash_tool.execute(command="true")
        assert "Exit code: 0" in result

    @pytest.mark.asyncio
    async def test_command_not_found(self, bash_tool):
        result = await bash_tool.execute(command="nonexistent_command_xyz")
        assert result.startswith("Exit code: 127")


class TestBashToolWorkingDir:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_runs_in_working_dir(self, bash_tool, temp_dir):
        result = await bash_tool.execute(command="pwd")
        assert Path(temp_dir).resolve().as_posix().lower() == Path(result.split("\n")[1]).resolve().as_posix().lower()

    @pytest.mark.asyncio
    async def test_defaults_to_cwd(self):
        tool = BashTool()
        result = await tool.execute(command="pwd")
        cwd = Path.cwd().resolve()
        assert cwd.as_posix().lower() == Path(result.split("\n")[1]).resolve().as_posix().lower()

    @pytest.mark.asyncio
    async def test_creates_file_in_working_dir(self, bash_tool, temp_dir):
        await bash_tool.execute(command="echo data > testfile.txt")
        assert (Path(temp_dir) / "testfile.txt").exists()
        assert (Path(temp_dir) / "testfile.txt").read_text().strip() == "data"


class TestBashToolTimeout:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_timeout_kills_process(self, bash_tool):
        result = await bash_tool.execute(command="sleep 10", timeout=1)
        assert "timed out" in result.lower()

    @pytest.mark.asyncio
    async def test_custom_timeout_parameter(self, bash_tool):
        result = await bash_tool.execute(command="echo quick", timeout=5)
        assert "Exit code: 0" in result

    @pytest.mark.asyncio
    async def test_fast_command_not_affected_by_timeout(self, bash_tool):
        result = await bash_tool.execute(command="echo done", timeout=60)
        assert "Exit code: 0" in result
        assert "done" in result


class TestBashToolSafety:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_blocks_rm_rf_root(self, bash_tool):
        result = await bash_tool.execute(command="rm -rf /")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_rm_rf_slash(self, bash_tool):
        result = await bash_tool.execute(command="rm -rf /etc")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_mkfs(self, bash_tool):
        result = await bash_tool.execute(command="mkfs.ext4 /dev/sda")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_dd(self, bash_tool):
        result = await bash_tool.execute(command="dd if=/dev/zero of=/dev/sda bs=1M")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_shutdown(self, bash_tool):
        result = await bash_tool.execute(command="shutdown -h now")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_reboot(self, bash_tool):
        result = await bash_tool.execute(command="reboot")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_poweroff(self, bash_tool):
        result = await bash_tool.execute(command="poweroff")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_init_0(self, bash_tool):
        result = await bash_tool.execute(command="init 0")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_fork_bomb(self, bash_tool):
        result = await bash_tool.execute(command=":(){ :|:& };:")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_blocks_direct_write_to_dev_sda(self, bash_tool):
        result = await bash_tool.execute(command="echo evil > /dev/sda")
        assert "blocked" in result.lower()

    @pytest.mark.asyncio
    async def test_allows_safe_rm(self, bash_tool, temp_dir):
        safe_file = Path(temp_dir) / "remove_me.txt"
        safe_file.write_text("to be deleted")
        result = await bash_tool.execute(command=f"rm {safe_file}")
        assert "blocked" not in result.lower()

    @pytest.mark.asyncio
    async def test_rm_current_dir_is_safe(self, bash_tool, temp_dir):
        (Path(temp_dir) / "trash.txt").write_text("junk")
        result = await bash_tool.execute(command="rm trash.txt")
        assert "Exit code: 0" in result
        assert "blocked" not in result.lower()


class TestBashToolOutputLimit:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_truncates_large_output(self, bash_tool):
        result = await bash_tool.execute(command="python3 -c \"print('x' * 300_000)\"")
        assert "truncated" in result

    @pytest.mark.asyncio
    async def test_does_not_truncate_small_output(self, bash_tool):
        result = await bash_tool.execute(command="echo short")
        assert "truncated" not in result


class TestBashToolEdgeCases:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_unicode_output(self, bash_tool):
        result = await bash_tool.execute(command="echo '你好世界 🌍'")
        assert "Exit code: 0" in result
        assert "你好世界" in result

    @pytest.mark.asyncio
    async def test_pipe_chain(self, bash_tool):
        result = await bash_tool.execute(command="echo '1\n2\n3' | wc -l")
        assert "Exit code: 0" in result
        assert "3" in result

    @pytest.mark.asyncio
    async def test_concurrent_execution(self, bash_tool):
        async def run():
            return await bash_tool.execute(command="echo ok")

        results = await asyncio.gather(run(), run())
        for r in results:
            assert "Exit code: 0" in r


class TestBashToolToolDefinition:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def bash_tool(self, temp_dir):
        return BashTool(working_dir=temp_dir)

    def test_name(self, bash_tool):
        assert bash_tool.name == "bash"

    def test_parameters_schema(self, bash_tool):
        schema = bash_tool.parameters
        assert schema["type"] == "object"
        assert "command" in schema["properties"]
        assert "timeout" in schema["properties"]
        assert "command" in schema["required"]

    def test_to_definition(self, bash_tool):
        definition = bash_tool.to_definition()
        assert definition["type"] == "function"
        assert definition["function"]["name"] == "bash"