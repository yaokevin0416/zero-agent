from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    """Global configuration for zero-agent.

    Values are read lazily from environment variables so they can be
    set at runtime (e.g. via dotenv) before the values are accessed.
    """

    @property
    def openai_api_key(self) -> str | None:
        return os.getenv("OPENAI_API_KEY")

    @property
    def openai_base_url(self) -> str | None:
        return os.getenv("OPENAI_BASE_URL")

    @property
    def openai_model(self) -> str:
        return os.getenv("OPENAI_MODEL", "gpt-4o")

    @property
    def max_iterations(self) -> int:
        return int(os.getenv("MAX_ITERATIONS", "10"))

    @property
    def working_dir(self) -> str:
        return os.getenv("WORKING_DIR", os.getcwd())

    @property
    def skill_dirs(self) -> str | None:
        return os.getenv("SKILL_DIRS")

    @property
    def agent_dirs(self) -> str | None:
        return os.getenv("AGENT_DIRS")

    @property
    def context_window_tokens(self) -> int:
        return int(os.getenv("CONTEXT_WINDOW_TOKENS", "256000"))

    @property
    def auto_compact_threshold(self) -> float:
        return float(os.getenv("AUTO_COMPACT_THRESHOLD", "0.8"))

    @property
    def micro_compact_preserve_tools(self) -> list[str]:
        val = os.getenv("MICRO_COMPACT_PRESERVE_TOOLS", "")
        return [t.strip() for t in val.split(",") if t.strip()]

    @property
    def conversation_storage_dir(self) -> str:
        return os.getenv(
            "CONVERSATION_STORAGE_DIR",
            os.path.join(os.path.expanduser("~"), ".zero", "conversations"),
        )


settings = Settings()