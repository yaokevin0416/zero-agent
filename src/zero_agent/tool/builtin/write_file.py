from __future__ import annotations

from pathlib import Path

from zero_agent.tool.base import BaseTool


class WriteFileTool(BaseTool):
    """Write content to a file safely within the working directory.

    Security features:
    - Resolves paths to absolute paths (follows symlinks)
    - Prevents directory traversal (path must be within working directory)
    - Limits write size to prevent disk abuse
    - Auto-creates parent directories when needed
    """

    name = "write_file"
    description = "Write content to a file safely within the working directory."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file from working directory",
            },
            "content": {
                "type": "string",
                "description": "Content to write to the file",
            },
            "mode": {
                "type": "string",
                "enum": ["overwrite", "append"],
                "description": "Write mode: 'overwrite' (default) replaces file, 'append' adds to end",
            },
            "max_size": {
                "type": "integer",
                "description": "Maximum bytes allowed to write (default 1048576 = 1MB)",
            },
        },
        "required": ["path", "content"],
    }

    DEFAULT_SIZE_LIMIT = 1024 * 1024  # 1MB

    def __init__(self, working_dir: str | None = None) -> None:
        if working_dir is not None:
            self._working_dir = Path(working_dir).resolve()
        else:
            self._working_dir = Path.cwd().resolve()

    async def execute(
        self,
        *,
        path: str,
        content: str,
        mode: str = "overwrite",
        max_size: int | None = None,
    ) -> str:
        size_limit = max_size if max_size is not None else self.DEFAULT_SIZE_LIMIT

        if mode not in ("overwrite", "append"):
            return f"Error: Invalid mode '{mode}', must be 'overwrite' or 'append'"

        try:
            input_path = Path(path)
            if input_path.is_absolute():
                abs_path = input_path.resolve()
            else:
                abs_path = (self._working_dir / input_path).resolve()

            if not abs_path.is_relative_to(self._working_dir):
                return (
                    f"Error: Access denied - path '{path}' resolves to "
                    f"'{abs_path}' which is outside working directory "
                    f"'{self._working_dir}'"
                )

            if abs_path.exists() and abs_path.is_dir():
                return f"Error: Path is a directory, not a file: {path}"

            content_bytes = content.encode("utf-8")
            if len(content_bytes) > size_limit:
                return f"Error: Content too large (exceeds {size_limit} bytes limit)"

            abs_path.parent.mkdir(parents=True, exist_ok=True)

            write_mode = "w" if mode == "overwrite" else "a"
            with open(abs_path, write_mode, encoding="utf-8") as f:
                f.write(content)

            return f"Successfully wrote {len(content_bytes)} bytes to {path}"

        except PermissionError:
            return f"Error: Permission denied: {path}"
        except OSError as exc:
            return f"Error writing file: {exc}"