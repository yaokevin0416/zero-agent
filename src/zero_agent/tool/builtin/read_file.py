from __future__ import annotations

from pathlib import Path

from zero_agent.tool.builtin._file_tool import FileToolMixin


class ReadFileTool(FileToolMixin):
    """Read contents of a file safely within the working directory.

    Security features:
    - Resolves paths to absolute paths (follows symlinks)
    - Prevents directory traversal (path must be within working directory)
    - Limits file size to prevent memory issues
    """

    name = "read_file"
    description = "Read contents of a file safely within the working directory."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from working directory",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum bytes to read (default 1048576 = 1MB)",
            },
        },
        "required": ["path"],
    }

    async def execute(
        self, *, path: str, limit: int | None = None
    ) -> str:
        """Read file contents safely.

        Args:
            path: Relative path to the file
            limit: Maximum bytes to read (default 1MB)

        Returns:
            File contents as string, or error message
        """
        size_limit = limit if limit is not None else self.DEFAULT_SIZE_LIMIT

        try:
            abs_path = self._resolve_safe_path(path)
        except ValueError as exc:
            return f"Error: {exc}"

        if not abs_path.exists():
            return f"Error: File not found: {path}"
        if not abs_path.is_file():
            return f"Error: Not a file: {path}"

        try:
            # Check file size before reading to avoid loading huge files
            if abs_path.stat().st_size > size_limit:
                return f"Error: File too large (exceeds {size_limit} bytes limit)"

            return abs_path.read_text(encoding="utf-8", errors="replace")

        except PermissionError:
            return f"Error: Permission denied: {path}"
        except OSError as exc:
            return f"Error reading file: {exc}"