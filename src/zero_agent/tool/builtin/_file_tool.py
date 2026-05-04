from __future__ import annotations

import os
import tempfile
from pathlib import Path

from zero_agent.config import settings
from zero_agent.tool.base import BaseTool


class FileToolMixin(BaseTool):
    """Mixin for file tools that operate within a working directory.

    Provides shared path resolution, size limiting, and atomic write
    functionality used by ReadFileTool, WriteFileTool, and EditFileTool.
    """

    DEFAULT_SIZE_LIMIT = 1024 * 1024  # 1MB

    def __init__(self, working_dir: str | None = None) -> None:
        if working_dir is not None:
            self._working_dir = Path(working_dir).resolve()
        else:
            self._working_dir = Path(settings.working_dir).resolve()

    def _resolve_safe_path(self, path: str) -> Path:
        """Resolve and validate that path is within the working directory.

        Raises ValueError if the resolved path escapes the working directory.
        """
        input_path = Path(path)
        if input_path.is_absolute():
            abs_path = input_path.resolve()
        else:
            abs_path = (self._working_dir / input_path).resolve()

        if not abs_path.is_relative_to(self._working_dir):
            raise ValueError("Access denied - path is outside the allowed directory")

        return abs_path

    @staticmethod
    def _atomic_write(abs_path: Path, content: str) -> None:
        """Write content atomically using temp file + rename.

        Ensures the target file is not corrupted if the process crashes
        mid-write. The temp file is placed in the same directory so the
        rename operation is atomic on POSIX filesystems.
        """
        tmp_fd, tmp_path = tempfile.mkstemp(
            dir=abs_path.parent, prefix=".tmp_write_"
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp_path, abs_path)
        except Exception:
            Path(tmp_path).unlink(missing_ok=True)
            raise