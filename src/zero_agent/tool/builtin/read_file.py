from __future__ import annotations

from pathlib import Path

from zero_agent.tool.base import BaseTool


class ReadFileTool(BaseTool):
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

    DEFAULT_SIZE_LIMIT = 1024 * 1024  # 1MB

    def __init__(self, working_dir: str | None = None) -> None:
        """Initialize with optional working directory (defaults to cwd)."""
        if working_dir is not None:
            self._working_dir = Path(working_dir).resolve()
        else:
            self._working_dir = Path.cwd().resolve()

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
            # Join with working directory first, then resolve
            # This ensures relative paths are interpreted relative to working_dir
            input_path = Path(path)
            if input_path.is_absolute():
                abs_path = input_path.resolve()
            else:
                abs_path = (self._working_dir / input_path).resolve()

            # Security check: path must be within working directory
            if not abs_path.is_relative_to(self._working_dir):
                return (
                    f"Error: Access denied - path '{path}' resolves to "
                    f"'{abs_path}' which is outside working directory "
                    f"'{self._working_dir}'"
                )

            # Check file exists and is a file
            if not abs_path.exists():
                return f"Error: File not found: {path}"
            if not abs_path.is_file():
                return f"Error: Not a file: {path}"

            # Read file contents with strict size limit
            # Use chunked reading to prevent memory issues with large files
            content_bytes = bytearray()
            with open(abs_path, "rb") as f:
                while True:
                    chunk = f.read(8192)  # 8KB chunks
                    if not chunk:
                        break
                    content_bytes.extend(chunk)
                    if len(content_bytes) > size_limit:
                        return f"Error: File too large (exceeds {size_limit} bytes limit)"
            return content_bytes.decode("utf-8", errors="replace")

        except PermissionError:
            return f"Error: Permission denied: {path}"
        except OSError as exc:
            return f"Error reading file: {exc}"