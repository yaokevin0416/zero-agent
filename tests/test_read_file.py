from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from zero_agent.tool.builtin.read_file import ReadFileTool


class TestReadFileTool:
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def read_tool(self, temp_dir):
        """Create a ReadFileTool with temp directory as working dir."""
        return ReadFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_read_normal_file(self, read_tool, temp_dir):
        """Test reading a normal file."""
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("Hello, World!")

        result = await read_tool.execute(path="test.txt")
        assert result == "Hello, World!"

    @pytest.mark.asyncio
    async def test_read_nested_file(self, read_tool, temp_dir):
        """Test reading a file in a subdirectory."""
        subdir = Path(temp_dir) / "subdir"
        subdir.mkdir()
        test_file = subdir / "nested.txt"
        test_file.write_text("Nested content")

        result = await read_tool.execute(path="subdir/nested.txt")
        assert result == "Nested content"

    @pytest.mark.asyncio
    async def test_blocks_directory_traversal(self, read_tool, temp_dir):
        """Test that ../ paths are blocked."""
        # Create a file outside temp_dir
        outside_file = Path(temp_dir).parent / "outside.txt"
        outside_file.write_text("Secret")

        try:
            result = await read_tool.execute(path="../outside.txt")
            assert "Error: Access denied" in result
            assert "outside the allowed directory" in result
        finally:
            outside_file.unlink()

    @pytest.mark.asyncio
    async def test_blocks_deep_traversal(self, read_tool):
        """Test that deep traversal paths are blocked."""
        result = await read_tool.execute(path="../../../../etc/passwd")
        assert "Error: Access denied" in result

    @pytest.mark.asyncio
    async def test_file_not_found(self, read_tool):
        """Test handling of non-existent file."""
        result = await read_tool.execute(path="nonexistent.txt")
        assert "Error: File not found" in result

    @pytest.mark.asyncio
    async def test_file_size_limit(self, read_tool, temp_dir):
        """Test that large files are rejected."""
        test_file = Path(temp_dir) / "large.txt"
        test_file.write_text("x" * 100)

        result = await read_tool.execute(path="large.txt", limit=50)
        assert "Error: File too large" in result
        assert "50 bytes limit" in result

    @pytest.mark.asyncio
    async def test_custom_size_limit_allows_small_file(self, read_tool, temp_dir):
        """Test that files under custom limit are allowed."""
        test_file = Path(temp_dir) / "small.txt"
        test_file.write_text("Small content")

        result = await read_tool.execute(path="small.txt", limit=100)
        assert result == "Small content"

    @pytest.mark.asyncio
    async def test_default_size_limit(self, read_tool, temp_dir):
        """Test default 1MB limit."""
        test_file = Path(temp_dir) / "medium.txt"
        content = "x" * (1024 * 100)  # 100KB
        test_file.write_text(content)

        result = await read_tool.execute(path="medium.txt")
        assert result == content

    @pytest.mark.asyncio
    async def test_directory_not_allowed(self, read_tool, temp_dir):
        """Test that directories are rejected."""
        subdir = Path(temp_dir) / "subdir"
        subdir.mkdir()

        result = await read_tool.execute(path="subdir")
        assert "Error: Not a file" in result

    @pytest.mark.asyncio
    async def test_absolute_path_within_working_dir(self, read_tool, temp_dir):
        """Test absolute path that resolves within working dir."""
        test_file = Path(temp_dir) / "abs_test.txt"
        test_file.write_text("Absolute path content")

        # Pass absolute path
        result = await read_tool.execute(path=str(test_file))
        assert result == "Absolute path content"

    @pytest.mark.asyncio
    async def test_symlink_within_directory(self, read_tool, temp_dir):
        """Test symlinks that resolve within working directory."""
        real_file = Path(temp_dir) / "real.txt"
        real_file.write_text("Real content")
        symlink = Path(temp_dir) / "link.txt"
        symlink.symlink_to(real_file)

        result = await read_tool.execute(path="link.txt")
        assert result == "Real content"

    @pytest.mark.asyncio
    async def test_symlink_outside_blocked(self, read_tool, temp_dir):
        """Test symlinks pointing outside working directory are blocked."""
        outside_file = Path(temp_dir).parent / "symlink_target.txt"
        outside_file.write_text("Target content")
        symlink = Path(temp_dir) / "bad_link.txt"
        symlink.symlink_to(outside_file)

        try:
            result = await read_tool.execute(path="bad_link.txt")
            assert "Error: Access denied" in result
        finally:
            outside_file.unlink()
            symlink.unlink()

    @pytest.mark.asyncio
    async def test_unicode_content(self, read_tool, temp_dir):
        """Test reading files with unicode content."""
        test_file = Path(temp_dir) / "unicode.txt"
        test_file.write_text("你好世界 🌍 ñoño", encoding="utf-8")

        result = await read_tool.execute(path="unicode.txt")
        assert result == "你好世界 🌍 ñoño"

    @pytest.mark.asyncio
    async def test_binary_file_with_invalid_utf8(self, read_tool, temp_dir):
        """Test handling of binary files with invalid UTF-8."""
        test_file = Path(temp_dir) / "binary.txt"
        test_file.write_bytes(b"Hello \xff\xfe World")

        result = await read_tool.execute(path="binary.txt")
        # Should replace invalid bytes
        assert "Hello" in result
        assert "World" in result