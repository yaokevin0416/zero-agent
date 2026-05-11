"""Context compaction middleware for the hook pipeline.

Registered as an ``on_llm_call`` hook, this middleware estimates token
usage and applies two layers of compaction when the context window
is exceeded:

Layer 1 (Micro): Replace old tool results with a placeholder.
Layer 2 (Summary): Generate an LLM summary, save full conversation
                   to disk, and replace memory with the summary.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Awaitable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from zero_agent.config import settings
from zero_agent.hooks.base import MiddlewareHook
from zero_agent.hooks.context import HookContext
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import Message
from zero_agent.memory.conversation import ConversationMemory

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


class CompactionMiddleware(MiddlewareHook):
    """Two-layer context compaction as an ``on_llm_call`` middleware.

    Usage::

        manager.register_middleware(
            "on_llm_call",
            CompactionMiddleware(llm=llm, micro_rounds=3),
            name="compaction", priority=50,
        )

    ``ctx.agent_state`` must carry ``system_prompt``, ``prompt``,
    and ``messages`` — ReActAgent does this automatically.
    """

    def __init__(
        self,
        llm: BaseLLM,
        micro_rounds: int = 3,
    ) -> None:
        self._llm = llm
        self._micro_rounds = micro_rounds

        from zero_agent.agent.react import ReActAgent

        self._summary_agent = ReActAgent(
            llm=llm,
            memory=ConversationMemory(),
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            max_iterations=1,
        )

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        if ctx.event_name != "on_llm_call":
            return await next_call(ctx)

        messages: list[Message] = ctx.messages
        if not messages:
            return await next_call(ctx)

        if await self._should_compact(messages):
            messages = self._micro_compact(messages)
            ctx.input = messages

            if await self._should_compact(messages):
                await self._summary_compact(ctx)

        return await next_call(ctx)

    # ------------------------------------------------------------------
    # Layer 1: Micro Compact
    # ------------------------------------------------------------------

    def _micro_compact(self, messages: list[Message]) -> list[Message]:
        """Replace tool results older than ``micro_rounds`` with a placeholder.

        A "round" is: one assistant message (with tool_calls) + its
        immediately following tool messages.  Tool results whose tool name
        appears in ``MICRO_COMPACT_PRESERVE_TOOLS`` are never replaced.
        """
        if self._micro_rounds <= 0:
            return messages

        preserve = set(settings.micro_compact_preserve_tools)
        result = list(messages)
        round_index = 0
        tool_end = -1

        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            if msg.role == "tool":
                if msg.content == PLACEHOLDER:
                    break
                if tool_end == -1:
                    tool_end = i
            elif msg.role == "assistant" and msg.tool_calls:
                if round_index >= self._micro_rounds and tool_end != -1:
                    tool_name_by_id = {tc.id: tc.name for tc in msg.tool_calls}
                    for j in range(i + 1, tool_end + 1):
                        m = result[j]
                        if m.role == "tool" and m.tool_call_id:
                            tool_name = tool_name_by_id.get(m.tool_call_id, "")
                            if tool_name not in preserve:
                                result[j] = Message(
                                    role="tool",
                                    content=PLACEHOLDER,
                                    tool_call_id=m.tool_call_id,
                                )
                round_index += 1
                tool_end = -1

        return result

    # ------------------------------------------------------------------
    # Layer 2: Summary Compact
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_tokens(messages: list[Message]) -> int:
        """Rough token estimation: total character count ÷ 4."""
        total = 0
        for m in messages:
            total += len(m.content or "")
            for tc in m.tool_calls or []:
                total += len(tc.arguments or "")
        return total // 4

    async def _should_compact(self, messages: list[Message]) -> bool:
        """Return True if the estimated token count exceeds the threshold."""
        window = await self._llm.get_context_window()
        threshold = int(window * settings.compact_threshold)
        return self._estimate_tokens(messages) > threshold

    async def _summary_compact(self, ctx: HookContext) -> None:
        """Generate summary, save to disk, and rewrite ctx.input."""
        messages: list[Message] = ctx.messages
        summary = await self._generate_summary(messages)
        filepath = self._save_to_disk(messages, summary)

        system_msg = Message(
            role="system",
            content=f"## Context Summary (full log: {filepath})\n\n{summary}",
        )
        user_msg = Message(role="user", content=ctx.agent_state.prompt)
        ctx.input = [
            Message(role="system", content=ctx.agent_state.system_prompt),
            system_msg,
            user_msg,
        ]
        ctx.agent_state.messages = ctx.input

    async def _generate_summary(self, messages: list[Message]) -> str:
        """Generate a structured summary using the summary agent."""
        await self._summary_agent.memory.clear()
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self._summary_agent.memory.add(msg)

        return await self._summary_agent.run(
            "Please provide a structured summary of the above conversation "
            "in the exact Markdown format specified in your instructions."
        )

    @staticmethod
    def _save_to_disk(messages: list[Message], summary: str) -> str:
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
