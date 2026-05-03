from __future__ import annotations

import re
from pathlib import Path

import whatthepatch
from whatthepatch.exceptions import HunkApplyException

from zero_agent.tool.builtin._file_tool import FileToolMixin


class EditFileTool(FileToolMixin):
    """Apply targeted edits to an existing file within the working directory.

    Supports two modes:
    - 'diff': Apply a unified diff string produced by the LLM.
    - 'search_replace': Replace an exact text match with new content.

    Security features:
    - Resolves paths to absolute paths (follows symlinks)
    - Prevents directory traversal (path must be within working directory)
    - Limits resulting file size to prevent disk abuse
    - Atomic writes to prevent file corruption on crash
    """

    name = "edit_file"
    description = (
        "Apply targeted edits to an existing file safely within the "
        "working directory. Supports two modes: "
        "'diff' (apply a unified diff string) or "
        "'search_replace' (replace exact old_text with new_text)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from working directory",
            },
            "mode": {
                "type": "string",
                "enum": ["diff", "search_replace"],
                "description": (
                    "Edit mode: 'diff' applies a unified diff string, "
                    "'search_replace' replaces old_text with new_text"
                ),
            },
            "diff": {
                "type": "string",
                "description": "Unified diff string to apply. REQUIRED when mode='diff'.",
            },
            "old_text": {
                "type": "string",
                "description": "Text to find and replace. REQUIRED when mode='search_replace'.",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text. REQUIRED when mode='search_replace'.",
            },
            "max_size": {
                "type": "integer",
                "description": "Maximum bytes allowed for resulting file (default 1048576 = 1MB)",
            },
        },
        "required": ["path", "mode"],
    }

    async def execute(
        self,
        *,
        path: str,
        mode: str,
        diff: str | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
        max_size: int | None = None,
    ) -> str:
        size_limit = max_size if max_size is not None else self.DEFAULT_SIZE_LIMIT

        # Validate authorization (path) before business logic (mode/params)
        try:
            abs_path = self._resolve_safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not abs_path.exists():
            return f"Error: File not found: {path}"
        if not abs_path.is_file():
            return f"Error: Not a file: {path}"

        # Validate mode and parameters after path authorization
        if mode not in ("diff", "search_replace"):
            return f"Error: Invalid mode '{mode}', must be 'diff' or 'search_replace'"

        try:
            original = abs_path.read_text(encoding="utf-8")
        except PermissionError:
            return f"Error: Permission denied: {path}"
        except OSError as exc:
            return f"Error reading file: {exc}"

        if mode == "diff":
            result = self._apply_diff_mode(original, diff)
        else:
            result = self._apply_search_replace_mode(original, old_text, new_text)

        if isinstance(result, str) and result.startswith("Error:"):
            return result

        new_content = result
        new_bytes = len(new_content.encode("utf-8"))
        if new_bytes > size_limit:
            return (
                f"Error: Resulting file would exceed {size_limit} bytes limit "
                f"(would be {new_bytes} bytes)"
            )

        try:
            self._atomic_write(abs_path, new_content)
        except PermissionError:
            return f"Error: Permission denied: {path}"
        except OSError as exc:
            return f"Error writing file: {exc}"

        return f"Successfully edited {path}"

    @staticmethod
    def _apply_diff_mode(original: str, diff: str | None) -> str:
        """Parse and apply a unified diff. Returns new content or error string."""
        if not diff:
            return "Error: 'diff' parameter is required when mode='diff'"

        try:
            patches = list(whatthepatch.parse_patch(diff))
        except Exception as exc:
            return f"Error: Failed to parse diff: {exc}"

        if not patches:
            return "Error: No valid diff found in the provided diff string"

        if len(patches) > 1:
            return "Error: Multi-file diffs are not supported. Provide a single file diff."

        try:
            result_lines = whatthepatch.apply_diff(patches[0], original)
        except HunkApplyException as exc:
            return (
                f"Error: Failed to apply diff: {exc}. "
                "The file may have changed since the diff was created."
            )
        except Exception as exc:
            return f"Error: Failed to apply diff: {exc}"

        new_content = "\n".join(result_lines)

        # Preserve trailing newline if original had one
        if original.endswith("\n") and not new_content.endswith("\n"):
            new_content += "\n"

        return new_content

    @staticmethod
    def _apply_search_replace_mode(
        original: str, old_text: str | None, new_text: str | None
    ) -> str:
        """Replace old_text with new_text. Returns new content or error string."""
        if old_text is None:
            return "Error: 'old_text' parameter is required when mode='search_replace'"
        if new_text is None:
            return "Error: 'new_text' parameter is required when mode='search_replace'"
        if old_text == "":
            return "Error: old_text cannot be empty"

        count = original.count(old_text)
        if count == 0:
            preview_lines = original.splitlines()[:5]
            preview = "\n".join(
                f"  {i + 1}: {line}" for i, line in enumerate(preview_lines)
            )
            return (
                "Error: old_text not found in file. "
                "Ensure the text matches exactly, including whitespace. "
                f"File starts with:\n{preview}"
            )
        if count > 1:
            occurrences = [
                original[:m.start()].count("\n") + 1
                for m in re.finditer(re.escape(old_text), original)
            ]
            return (
                f"Error: old_text found {count} times at lines {occurrences}. "
                "Provide more context to uniquely identify the location."
            )

        return original.replace(old_text, new_text, 1)