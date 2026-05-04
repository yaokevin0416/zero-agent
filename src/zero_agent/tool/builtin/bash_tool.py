from __future__ import annotations

import asyncio
import os
import re
import signal
from pathlib import Path

from zero_agent.config import settings
from zero_agent.tool.base import BaseTool

_DANGEROUS_PATTERNS: list[str] = [
    r"\brm\s+(?:-[a-zA-Z]*f[a-zA-Z]*\s*)+(?:\/|\/\s|~\s|--no-preserve-root)",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bformat\s+[A-Z]:",
    r"\b(?:shutdown|reboot|poweroff|halt)\b",
    r"\binit\s+[06]",
    r":\(\)\{",
    r">\s*/dev/sda",
]


class BashTool(BaseTool):
    """Execute a bash command within a working directory.

    Security features:
    - Working directory sandbox — commands run relative to a configurable
      working directory (defaults to cwd)
    - Dangerous command blacklist — prevents ``rm -rf /``, ``mkfs``,
      ``dd``, ``shutdown``, fork bombs, etc.
    - Configurable timeout — kills the process if it exceeds the limit
    - Output size limiting — truncates stdout if it exceeds the limit

    The captured stdout and stderr are returned together with the exit code.
    """

    name = "bash"
    description = (
        "Execute a bash command safely within the working directory. "
        "Returns exit code, stdout, and stderr. "
        "Dangerous commands (rm -rf /, mkfs, dd, shutdown, etc.) are blocked."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute",
            },
            "timeout": {
                "type": "integer",
                "description": (
                    "Maximum seconds the command is allowed to run "
                    "(default 30). The process is killed if it exceeds the limit."
                ),
            },
        },
        "required": ["command"],
    }

    DEFAULT_TIMEOUT = 30
    DEFAULT_OUTPUT_LIMIT = 256 * 1024  # 256 KB

    def __init__(self, working_dir: str | None = None) -> None:
        if working_dir is not None:
            self._working_dir = Path(working_dir).resolve()
        else:
            self._working_dir = Path(settings.working_dir).resolve()

    async def execute(
        self, *, command: str, timeout: int | None = None
    ) -> str:
        cmd_timeout = timeout if timeout is not None else self.DEFAULT_TIMEOUT

        for pattern in _DANGEROUS_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return "Error: Command blocked for safety reasons"

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=str(self._working_dir),
                start_new_session=True,
            )

            try:
                stdout, _ = await asyncio.wait_for(
                    proc.communicate(), timeout=cmd_timeout
                )
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
                return (
                    f"Error: Command timed out after {cmd_timeout} seconds "
                    f"(exit code: {proc.returncode})"
                )

            output = stdout.decode("utf-8", errors="replace") if stdout else ""

            output_bytes = output.encode("utf-8")
            if len(output_bytes) > self.DEFAULT_OUTPUT_LIMIT:
                truncated = output_bytes[: self.DEFAULT_OUTPUT_LIMIT]
                output = (
                    truncated.decode("utf-8", errors="replace")
                    + f"\n\n... output truncated (exceeded {self.DEFAULT_OUTPUT_LIMIT} bytes)"
                )

            lines = [f"Exit code: {proc.returncode}"]
            if output.strip():
                lines.append(output.strip())
            return "\n".join(lines)

        except FileNotFoundError:
            return "Error: Shell not available"
        except OSError as exc:
            return f"Error executing command: {exc}"