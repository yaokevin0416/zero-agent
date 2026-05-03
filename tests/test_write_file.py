from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from zero_agent.tool.builtin.write_file import WriteFileTool


class TestWriteFileTool:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def write_tool(self, temp_dir):
        return WriteFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_create_new_file(self, write_tool, temp_dir):
        result = await write_tool.execute(path="hello.txt", content="Hello, World!")
        assert "Successfully wrote" in result
        assert (Path(temp_dir) / "hello.txt").read_text() == "Hello, World!"

    @pytest.mark.asyncio
    async def test_overwrite_existing_file(self, write_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("Old content")

        result = await write_tool.execute(path="test.txt", content="New content")
        assert "Successfully wrote" in result
        assert test_file.read_text() == "New content"

    @pytest.mark.asyncio
    async def test_append_to_existing_file(self, write_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("First line\n")

        result = await write_tool.execute(
            path="test.txt", content="Second line\n", mode="append"
        )
        assert "Successfully wrote" in result
        assert test_file.read_text() == "First line\nSecond line\n"

    @pytest.mark.asyncio
    async def test_append_creates_new_file(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="new.txt", content="Appended content", mode="append"
        )
        assert "Successfully wrote" in result
        assert (Path(temp_dir) / "new.txt").read_text() == "Appended content"

    @pytest.mark.asyncio
    async def test_auto_create_parent_directory(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="subdir/nested/dir/file.txt", content="Deep content"
        )
        assert "Successfully wrote" in result
        assert (Path(temp_dir) / "subdir" / "nested" / "dir" / "file.txt").read_text() == "Deep content"

    @pytest.mark.asyncio
    async def test_blocks_directory_traversal(self, write_tool, temp_dir):
        result = await write_tool.execute(path="../outside.txt", content="Secret")
        assert "Error: Access denied" in result
        assert "outside the allowed directory" in result

    @pytest.mark.asyncio
    async def test_blocks_deep_traversal(self, write_tool):
        result = await write_tool.execute(
            path="../../../../tmp/evil.txt", content="Evil"
        )
        assert "Error: Access denied" in result

    @pytest.mark.asyncio
    async def test_symlink_outside_blocked(self, write_tool, temp_dir):
        outside_file = Path(temp_dir).parent / "symlink_target.txt"
        outside_file.write_text("Target")
        symlink = Path(temp_dir) / "bad_link"
        symlink.symlink_to(outside_file)

        try:
            result = await write_tool.execute(path="bad_link", content="Evil")
            assert "Error: Access denied" in result
        finally:
            symlink.unlink()
            outside_file.unlink()

    @pytest.mark.asyncio
    async def test_write_size_limit_rejects_large_content(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="big.txt", content="x" * 100, max_size=50
        )
        assert "Error: Content too large" in result
        assert "50 bytes limit" in result

    @pytest.mark.asyncio
    async def test_write_size_limit_allows_small_content(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="small.txt", content="Small content", max_size=100
        )
        assert "Successfully wrote" in result

    @pytest.mark.asyncio
    async def test_write_to_directory_path_rejected(self, write_tool, temp_dir):
        subdir = Path(temp_dir) / "subdir"
        subdir.mkdir()

        result = await write_tool.execute(path="subdir", content="Oops")
        assert "Error: Path is a directory" in result

    @pytest.mark.asyncio
    async def test_invalid_mode_rejected(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="test.txt", content="Oops", mode="invalid"
        )
        assert "Error: Invalid mode" in result

    @pytest.mark.asyncio
    async def test_unicode_content(self, write_tool, temp_dir):
        result = await write_tool.execute(
            path="unicode.txt", content="你好世界 🌍 ñoño"
        )
        assert "Successfully wrote" in result
        assert (Path(temp_dir) / "unicode.txt").read_text() == "你好世界 🌍 ñoño"

    @pytest.mark.asyncio
    async def test_absolute_path_within_working_dir(self, write_tool, temp_dir):
        test_file = Path(temp_dir) / "abs_test.txt"

        result = await write_tool.execute(
            path=str(test_file), content="Absolute content"
        )
        assert "Successfully wrote" in result
        assert test_file.read_text() == "Absolute content"

    @pytest.mark.asyncio
    async def test_report_written_bytes(self, write_tool, temp_dir):
        content = "Hello"
        expected_bytes = len(content.encode("utf-8"))

        result = await write_tool.execute(path="bytes.txt", content=content)
        assert f"wrote {expected_bytes} bytes" in result