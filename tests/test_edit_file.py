from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from zero_agent.tool.builtin.edit_file import EditFileTool


class TestEditFileToolDiffMode:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_apply_single_line_change(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\nline3\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,3 +1,3 @@\n"
            " line1\n"
            "-line2\n"
            "+line2_modified\n"
            " line3\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nline2_modified\nline3\n"

    @pytest.mark.asyncio
    async def test_apply_insert_only(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline3\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,2 +1,3 @@\n"
            " line1\n"
            "+line2\n"
            " line3\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nline2\nline3\n"

    @pytest.mark.asyncio
    async def test_apply_deletion_only(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\nline3\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,3 +1,2 @@\n"
            " line1\n"
            "-line2\n"
            " line3\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nline3\n"

    @pytest.mark.asyncio
    async def test_diff_empty_string(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=""
        )
        assert "Error:" in result
        assert "required" in result

    @pytest.mark.asyncio
    async def test_diff_none_value(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(path="test.txt", mode="diff")
        assert "Error:" in result
        assert "required" in result

    @pytest.mark.asyncio
    async def test_diff_invalid_format(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff="this is not a diff"
        )
        assert "Error:" in result

    @pytest.mark.asyncio
    async def test_diff_mismatched_context(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("actual content\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,1 +1,1 @@\n"
            "-wrong content\n"
            "+new content\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Error:" in result

    @pytest.mark.asyncio
    async def test_diff_multi_hunk(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\nline3\nline4\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " line1\n"
            "-line2\n"
            "+LINE2\n"
            "@@ -3,2 +3,2 @@\n"
            " line3\n"
            "-line4\n"
            "+LINE4\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nLINE2\nline3\nLINE4\n"

    @pytest.mark.asyncio
    async def test_diff_preserves_trailing_newline(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\n")

        diff = (
            "--- a/test.txt\n"
            "+++ b/test.txt\n"
            "@@ -1,2 +1,2 @@\n"
            " line1\n"
            "-line2\n"
            "+line2_modified\n"
        )
        result = await edit_tool.execute(
            path="test.txt", mode="diff", diff=diff
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nline2_modified\n"


class TestEditFileToolSearchReplaceMode:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_replace_single_occurrence(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("hello world\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="world",
            new_text="Python",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "hello Python\n"

    @pytest.mark.asyncio
    async def test_replace_multiline(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("def foo():\n    pass\n\ndef bar():\n    pass\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="def foo():\n    pass",
            new_text="def foo():\n    return 42",
        )
        assert "Successfully edited" in result
        assert "return 42" in test_file.read_text()

    @pytest.mark.asyncio
    async def test_replace_with_empty_new_text(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\nline3\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="\nline2",
            new_text="",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "line1\nline3\n"

    @pytest.mark.asyncio
    async def test_replace_preserves_surrounding_context(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("aaa\nbbb\nccc\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="bbb",
            new_text="BBB",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "aaa\nBBB\nccc\n"

    @pytest.mark.asyncio
    async def test_old_text_not_found(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("line1\nline2\nline3\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="not present",
            new_text="replacement",
        )
        assert "Error:" in result
        assert "not found" in result
        assert "  1:" in result  # preview includes line numbers

    @pytest.mark.asyncio
    async def test_old_text_found_multiple_times(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("dup\nother\ndup\nmore\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="dup",
            new_text="unique",
        )
        assert "Error:" in result
        assert "2 times" in result
        assert "lines" in result

    @pytest.mark.asyncio
    async def test_old_text_empty(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="",
            new_text="replacement",
        )
        assert "Error:" in result
        assert "cannot be empty" in result

    @pytest.mark.asyncio
    async def test_missing_old_text(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            new_text="replacement",
        )
        assert "Error:" in result
        assert "old_text" in result

    @pytest.mark.asyncio
    async def test_missing_new_text(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="content",
        )
        assert "Error:" in result
        assert "new_text" in result

    @pytest.mark.asyncio
    async def test_new_text_same_as_old_text(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("unchanged\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="unchanged",
            new_text="unchanged",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "unchanged\n"


class TestEditFileToolSecurity:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_blocks_directory_traversal(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="../outside.txt",
            mode="search_replace",
            old_text="old",
            new_text="new",
        )
        assert "Error: Access denied" in result

    @pytest.mark.asyncio
    async def test_blocks_deep_traversal(self):
        tool = EditFileTool()
        result = await tool.execute(
            path="../../../../tmp/evil.txt",
            mode="search_replace",
            old_text="old",
            new_text="new",
        )
        assert "Error: Access denied" in result

    @pytest.mark.asyncio
    async def test_symlink_outside_blocked(self, edit_tool, temp_dir):
        outside_file = Path(temp_dir).parent / "symlink_target_edit.txt"
        outside_file.write_text("Target")
        symlink = Path(temp_dir) / "bad_link"
        symlink.symlink_to(outside_file)

        try:
            result = await edit_tool.execute(
                path="bad_link",
                mode="search_replace",
                old_text="Target",
                new_text="Evil",
            )
            assert "Error: Access denied" in result
        finally:
            symlink.unlink()
            outside_file.unlink()

    @pytest.mark.asyncio
    async def test_absolute_path_within_working_dir(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "abs_test.txt"
        test_file.write_text("original\n")

        result = await edit_tool.execute(
            path=str(test_file),
            mode="search_replace",
            old_text="original",
            new_text="updated",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "updated\n"


class TestEditFileToolFileValidation:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_file_not_found(self, edit_tool, temp_dir):
        result = await edit_tool.execute(
            path="nonexistent.txt",
            mode="search_replace",
            old_text="old",
            new_text="new",
        )
        assert "Error: File not found" in result

    @pytest.mark.asyncio
    async def test_directory_path_rejected(self, edit_tool, temp_dir):
        subdir = Path(temp_dir) / "subdir"
        subdir.mkdir()

        result = await edit_tool.execute(
            path="subdir",
            mode="search_replace",
            old_text="old",
            new_text="new",
        )
        assert "Error: Not a file" in result

    @pytest.mark.asyncio
    async def test_invalid_mode(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("content\n")

        result = await edit_tool.execute(
            path="test.txt", mode="invalid", old_text="c", new_text="d"
        )
        assert "Error: Invalid mode" in result

    @pytest.mark.asyncio
    async def test_unicode_content(self, edit_tool, temp_dir):
        test_file = Path(temp_dir) / "unicode.txt"
        test_file.write_text("你好世界 🌍\n")

        result = await edit_tool.execute(
            path="unicode.txt",
            mode="search_replace",
            old_text="你好",
            new_text="再见",
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "再见世界 🌍\n"


class TestEditFileToolSizeLimits:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_result_size_limit_rejects_large_result(
        self, edit_tool, temp_dir
    ):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("small\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="small",
            new_text="x" * 200,
            max_size=100,
        )
        assert "Error:" in result
        assert "exceed" in result

    @pytest.mark.asyncio
    async def test_result_size_limit_allows_small_result(
        self, edit_tool, temp_dir
    ):
        test_file = Path(temp_dir) / "test.txt"
        test_file.write_text("small\n")

        result = await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="small",
            new_text="moderate",
            max_size=100,
        )
        assert "Successfully edited" in result
        assert test_file.read_text() == "moderate\n"

    @pytest.mark.asyncio
    async def test_default_size_limit(self, edit_tool, temp_dir):
        assert edit_tool.DEFAULT_SIZE_LIMIT == 1024 * 1024


class TestEditFileToolAtomicWrite:
    @pytest.fixture
    def temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            yield tmp

    @pytest.fixture
    def edit_tool(self, temp_dir):
        return EditFileTool(working_dir=temp_dir)

    @pytest.mark.asyncio
    async def test_original_unchanged_on_search_failure(
        self, edit_tool, temp_dir
    ):
        test_file = Path(temp_dir) / "test.txt"
        original_content = "original content\n"
        test_file.write_text(original_content)

        await edit_tool.execute(
            path="test.txt",
            mode="search_replace",
            old_text="not found",
            new_text="replacement",
        )
        assert test_file.read_text() == original_content

    @pytest.mark.asyncio
    async def test_original_unchanged_on_diff_failure(
        self, edit_tool, temp_dir
    ):
        test_file = Path(temp_dir) / "test.txt"
        original_content = "original content\n"
        test_file.write_text(original_content)

        await edit_tool.execute(
            path="test.txt",
            mode="diff",
            diff="not a valid diff",
        )
        assert test_file.read_text() == original_content