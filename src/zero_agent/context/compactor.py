"""Three-layer context compression module.

Layer 1 (Micro):  Replace old tool results with placeholders before each LLM call.
Layer 2 (Auto):   When cumulative tokens exceed threshold, save full conversation
                   to disk and replace with LLM-generated summary.
Layer 3 (Manual): CompactTool allows the LLM to trigger the same mechanism on demand.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from zero_agent.config import settings
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import Message
from zero_agent.memory.base import BaseMemory
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.tool.base import BaseTool

SUMMARY_SYSTEM_PROMPT = """\
You are a context summarization specialist for an AI agent.
Analyze the conversation history and produce a structured summary in Markdown.

Include these sections:

## Task
The user's original request in one sentence.

## Progress
- Key completed steps in chronological order.

## Key Findings & Decisions
- Important discoveries, decisions, or constraints identified.

## Pending
- Tasks not yet completed.

## Important Context
- Critical information to preserve: file paths, code patterns, error messages, etc.

Be thorough. All information needed to continue without re-reading the original \
conversation must be captured.
"""

PLACEHOLDER = "[Previous tool result omitted — see context summary]"


class ContextCompactor:
    """Three-layer context compression manager."""

    def __init__(
        self,
        llm: BaseLLM,
        memory: BaseMemory,
        micro_rounds: int = 3,
    ) -> None:
        self._llm = llm
        self._memory = memory
        self._micro_rounds = micro_rounds
        self._compact_tool_name = "compact"

        from zero_agent.agent.react import ReActAgent

        self._summary_agent = ReActAgent(
            llm=llm,
            memory=ConversationMemory(),
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            max_iterations=1,
        )

    # ------------------------------------------------------------------
    # Layer 1: Micro Compact
    # ------------------------------------------------------------------

    def micro_compact(self, messages: list[Message]) -> list[Message]:
        """Replace tool results older than ``micro_rounds`` with a placeholder.

        A "round" is: one assistant message (with tool_calls) + its immediately
        following tool messages.  Tool results whose tool name appears in
        ``MICRO_COMPACT_PRESERVE_TOOLS`` are never replaced.
        """
        preserve = set(settings.micro_compact_preserve_tools)

        if not messages or self._micro_rounds <= 0:
            return messages

        rounds: list[list[int]] = []
        current_round: list[int] = []

        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if msg.role == "tool":
                current_round.insert(0, i)
            elif msg.role == "assistant" and msg.tool_calls:
                current_round.insert(0, i)
                rounds.insert(0, current_round)
                current_round = []
            else:
                if current_round:
                    rounds.insert(0, current_round)
                    current_round = []

        if current_round:
            rounds.insert(0, current_round)

        if len(rounds) <= self._micro_rounds:
            return messages

        result = list(messages)
        for rnd in rounds[: -self._micro_rounds]:
            tool_name_by_id: dict[str, str] = {}
            for idx in rnd:
                m = result[idx]
                if m.role == "assistant" and m.tool_calls:
                    for tc in m.tool_calls:
                        tool_name_by_id[tc.id] = tc.name

            for idx in rnd:
                m = result[idx]
                if m.role == "tool" and m.tool_call_id:
                    tool_name = tool_name_by_id.get(m.tool_call_id, "")
                    if tool_name not in preserve:
                        result[idx] = Message(
                            role="tool",
                            content=PLACEHOLDER,
                            tool_call_id=m.tool_call_id,
                        )

        return result

    # ------------------------------------------------------------------
    # Layer 2: Auto Compact
    # ------------------------------------------------------------------

    async def should_auto_compact(self, cumulative_tokens: int) -> bool:
        """Return True if cumulative prompt tokens exceed the threshold."""
        window = await self._llm.get_context_window()
        threshold = int(window * settings.auto_compact_threshold)
        return cumulative_tokens > threshold

    # ------------------------------------------------------------------
    # Layer 2 & 3: Shared Compaction Logic
    # ------------------------------------------------------------------

    async def compact(self, messages: list[Message]) -> tuple[list[Message], str]:
        """Execute the full compaction pipeline.

        Returns a tuple of (new_messages, summary_text).
        """
        summary = await self._generate_summary(messages)

        filepath = self._save_to_disk(messages, summary)

        await self._memory.clear()
        system_msg = Message(
            role="system",
            content=f"## Context Summary (full log: {filepath})\n\n{summary}",
        )
        await self._memory.add(system_msg)

        return [system_msg], summary

    async def _generate_summary(self, messages: list[Message]) -> str:
        """Generate a structured summary using the dedicated summary agent."""
        await self._summary_agent.memory.clear()
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self._summary_agent.memory.add(msg)

        return await self._summary_agent.run(
            "Please provide a structured summary of the above conversation "
            "in the exact Markdown format specified in your instructions."
        )

    def _save_to_disk(self, messages: list[Message], summary: str) -> str:
        """Serialize the full conversation to disk, return the file path."""
        storage_dir = Path(settings.conversation_storage_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        filepath = storage_dir / f"{timestamp}.json"

        data = {
            "compacted_at": timestamp,
            "summary": summary,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in (m.tool_calls or [])
                    ],
                    "tool_call_id": m.tool_call_id,
                }
                for m in messages
            ],
        }

        filepath.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return str(filepath)


class CompactTool(BaseTool):
    """Tool that allows the LLM to manually trigger context compaction."""

    name = "compact"
    description = (
        "Compress the conversation context to save tokens. "
        "Saves the full conversation to disk and replaces history "
        "with a structured summary."
    )
    parameters = {
        "type": "object",
        "properties": {},
        "required": [],
    }

    def __init__(self, compactor: ContextCompactor) -> None:
        self._compactor = compactor

    async def execute(self, **kwargs) -> str:
        messages = await self._compactor._memory.get()
        _, summary = await self._compactor.compact(messages)
        return summary
