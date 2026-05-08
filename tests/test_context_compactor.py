from __future__ import annotations

import json

import pytest

from zero_agent.context.compactor import ContextCompactor, PLACEHOLDER
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.memory.conversation import ConversationMemory


class MockLLM(BaseLLM):
    """Deterministic mock LLM for testing context compaction."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        context_window: int = 1000,
    ) -> None:
        self._responses = list(responses or [])
        self._idx = 0
        self._context_window = context_window

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        if not self._responses:
            return LLMResponse(content="mock", finish_reason="stop")
        resp = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return resp

    async def chat_stream(self, messages: list[Message], **kwargs):
        raise NotImplementedError

    async def get_context_window(self) -> int:
        return self._context_window


def _mk_round(
    content: str = "",
    tool_calls: list[ToolCall] | None = None,
    tool_msgs: list[Message] | None = None,
) -> list[Message]:
    msgs: list[Message] = []
    if tool_calls:
        msgs.append(Message(role="assistant", content=content, tool_calls=tool_calls))
    msgs.extend(tool_msgs or [])
    return msgs


# ------------------------------------------------------------------
# Micro Compact tests
# ------------------------------------------------------------------


class TestMicroCompact:
    @pytest.mark.asyncio
    async def test_no_compaction_when_few_rounds(self) -> None:
        """1 round with micro_rounds=3 — nothing replaced."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=3)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
            *_mk_round(
                tool_calls=[ToolCall(id="c1", name="calc", arguments="{}")],
                tool_msgs=[Message(role="tool", content="result", tool_call_id="c1")],
            ),
        ]
        result = compactor.micro_compact(messages)
        tool_contents = [m.content for m in result if m.role == "tool"]
        assert all(c != PLACEHOLDER for c in tool_contents)

    @pytest.mark.asyncio
    async def test_replaces_old_tool_results(self) -> None:
        """4 rounds, micro_rounds=3 — round 0 replaced, rounds 1-3 kept."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=3)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
        ]
        for i in range(4):
            messages.extend(
                _mk_round(
                    tool_calls=[ToolCall(id=f"c{i}", name="calc", arguments="{}")],
                    tool_msgs=[
                        Message(role="tool", content=f"result{i}", tool_call_id=f"c{i}")
                    ],
                )
            )
        result = compactor.micro_compact(messages)
        tool_msgs = [m for m in result if m.role == "tool"]
        assert tool_msgs[0].content == PLACEHOLDER
        assert tool_msgs[1].content == "result1"
        assert tool_msgs[2].content == "result2"
        assert tool_msgs[3].content == "result3"

    @pytest.mark.asyncio
    async def test_preserves_tool_in_preserve_list(self, monkeypatch) -> None:
        """Old rounds with tool in preserve list keep original content."""
        monkeypatch.setenv("MICRO_COMPACT_PRESERVE_TOOLS", "todowrite")
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=2)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
            *_mk_round(
                tool_calls=[ToolCall(id="c0", name="todowrite", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="plan", tool_call_id="c0"),
                ],
            ),
            *_mk_round(
                tool_calls=[ToolCall(id="c1", name="bash", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="output", tool_call_id="c1"),
                ],
            ),
            *_mk_round(
                tool_calls=[ToolCall(id="c2", name="calc", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="42", tool_call_id="c2"),
                ],
            ),
        ]
        result = compactor.micro_compact(messages)
        tool_msgs = [m for m in result if m.role == "tool"]
        assert tool_msgs[0].content == "plan"  # preserve
        assert tool_msgs[1].content == "output"  # within 2 rounds
        assert tool_msgs[2].content == "42"  # within 2 rounds

    @pytest.mark.asyncio
    async def test_only_replaces_tool_role(self) -> None:
        """Assistant and user messages untouched; only tool role affected."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=1)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="hi"),
            *_mk_round(
                tool_calls=[ToolCall(id="c0", name="calc", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="old", tool_call_id="c0"),
                ],
            ),
            *_mk_round(
                tool_calls=[ToolCall(id="c1", name="bash", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="new", tool_call_id="c1"),
                ],
            ),
        ]
        result = compactor.micro_compact(messages)
        assert result[0].role == "system" and result[0].content == "sys"
        assert result[1].role == "user" and result[1].content == "hi"
        assert result[2].role == "assistant" and result[2].tool_calls is not None
        assert result[3].role == "tool" and result[3].content == PLACEHOLDER
        assert result[4].role == "assistant" and result[4].tool_calls is not None
        assert result[5].role == "tool" and result[5].content == "new"

    @pytest.mark.asyncio
    async def test_keeps_tool_call_id(self) -> None:
        """Replaced tool messages retain their tool_call_id."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=1)
        messages = [
            Message(role="system", content="sys"),
            *_mk_round(
                tool_calls=[ToolCall(id="old_id", name="calc", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="old", tool_call_id="old_id"),
                ],
            ),
            *_mk_round(
                tool_calls=[ToolCall(id="new_id", name="bash", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="new", tool_call_id="new_id"),
                ],
            ),
        ]
        result = compactor.micro_compact(messages)
        tool_msgs = [m for m in result if m.role == "tool"]
        assert tool_msgs[0].content == PLACEHOLDER
        assert tool_msgs[0].tool_call_id == "old_id"
        assert tool_msgs[1].tool_call_id == "new_id"

    @pytest.mark.asyncio
    async def test_micro_rounds_zero_disables(self) -> None:
        """micro_rounds=0 disables all replacement."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=0)
        messages = [
            Message(role="system", content="sys"),
            *_mk_round(
                tool_calls=[ToolCall(id="c0", name="calc", arguments="{}")],
                tool_msgs=[
                    Message(role="tool", content="result", tool_call_id="c0"),
                ],
            ),
        ]
        result = compactor.micro_compact(messages)
        tool_msgs = [m for m in result if m.role == "tool"]
        assert tool_msgs[0].content == "result"

    @pytest.mark.asyncio
    async def test_empty_messages(self) -> None:
        """Empty message list returns unchanged."""
        llm = MockLLM()
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=3)
        result = compactor.micro_compact([])
        assert result == []


# ------------------------------------------------------------------
# Should Auto Compact tests
# ------------------------------------------------------------------


class TestShouldCompact:
    @pytest.mark.asyncio
    async def test_below_threshold(self) -> None:
        """Small messages below 80% of context window — no trigger."""
        llm = MockLLM(context_window=1000)
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory)
        messages = [Message(role="user", content="hi")]
        assert not await compactor.should_compact(messages)

    @pytest.mark.asyncio
    async def test_above_threshold(self) -> None:
        """Large messages above 80% of context window — trigger."""
        llm = MockLLM(context_window=100)
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory)
        messages = [Message(role="user", content="x" * 500)]
        assert await compactor.should_compact(messages)

    @pytest.mark.asyncio
    async def test_at_threshold_boundary(self) -> None:
        """At exactly 80% of 1000 — no trigger (strict >)."""
        llm = MockLLM(context_window=1000)
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory)
        messages = [Message(role="user", content="x" * 3200)]
        assert not await compactor.should_compact(messages)


# ------------------------------------------------------------------
# Compact (full pipeline) tests
# ------------------------------------------------------------------


class TestCompact:
    @pytest.mark.asyncio
    async def test_clears_memory_and_adds_summary(self) -> None:
        """After compact, memory has one system message with summary."""
        llm = MockLLM(responses=[
            LLMResponse(content="## Task\nDo stuff\n## Progress\n- Done", finish_reason="stop"),
        ])
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory)
        messages = [
            Message(role="system", content="sys"),
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
        ]
        new_msgs, summary = await compactor.summary_compact(messages)
        assert "Do stuff" in summary
        assert len(new_msgs) == 1
        assert new_msgs[0].role == "system"
        assert "Do stuff" in new_msgs[0].content
        history = await memory.get()
        assert len(history) == 1
        assert history[0].role == "system"
        assert "Do stuff" in history[0].content

    @pytest.mark.asyncio
    async def test_saves_to_disk(self, tmp_path, monkeypatch) -> None:
        """Full conversation is serialized to the configured directory."""
        monkeypatch.setenv("CONVERSATION_STORAGE_DIR", str(tmp_path))
        llm = MockLLM(responses=[
            LLMResponse(content="## Summary\nDone.", finish_reason="stop"),
        ])
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory)
        messages = [
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi"),
        ]
        await compactor.summary_compact(messages)
        files = list(tmp_path.glob("*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text())
        assert data["summary"] == "## Summary\nDone."
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][0]["content"] == "hello"


# ------------------------------------------------------------------
# Integration: ReActAgent with compactor
# ------------------------------------------------------------------


class TestReActAgentCompactor:
    """End-to-end tests for ReActAgent with compactor integration."""

    @pytest.mark.asyncio
    async def test_micro_compact_in_loop(self) -> None:
        """Agent with compactor replaces old tool results during loop."""
        from zero_agent.agent.react import ReActAgent
        from zero_agent.tool.builtin.calculator import CalculatorTool
        from zero_agent.tool.registry import ToolRegistry

        llm = MockLLM(responses=[
            # Round 1: tool call
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c0", name="calculator", arguments='{"expression": "1+1"}'),
                ],
                finish_reason="tool_calls",
            ),
            # Round 2: tool call
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c1", name="calculator", arguments='{"expression": "2+2"}'),
                ],
                finish_reason="tool_calls",
            ),
            # Round 3: tool call
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c2", name="calculator", arguments='{"expression": "3+3"}'),
                ],
                finish_reason="tool_calls",
            ),
            # Round 4: tool call
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c3", name="calculator", arguments='{"expression": "4+4"}'),
                ],
                finish_reason="tool_calls",
            ),
            # Final answer
            LLMResponse(content="All done.", finish_reason="stop"),
        ])
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=2)

        agent = ReActAgent(llm=llm, tools=tools, memory=memory, compactor=compactor)
        result = await agent.run("Calculate many things")
        assert result == "All done."

    @pytest.mark.asyncio
    async def test_auto_compact_triggers(self, tmp_path, monkeypatch) -> None:
        """Agent auto-compacts before LLM call when messages exceed threshold."""
        from zero_agent.agent.react import ReActAgent
        from zero_agent.tool.builtin.calculator import CalculatorTool
        from zero_agent.tool.registry import ToolRegistry

        monkeypatch.setenv("CONVERSATION_STORAGE_DIR", str(tmp_path))
        monkeypatch.setenv("COMPACT_THRESHOLD", "0.5")

        llm = MockLLM(responses=[
            # Iteration 1: tool call (produces enough chars to trigger next round)
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(id="c0", name="calculator", arguments='{"expression": "1+1"}'),
                ],
                finish_reason="tool_calls",
            ),
            # Compact: summary LLM call
            LLMResponse(content="## Summary\nCompacted.", finish_reason="stop"),
            # Final answer after rebuild
            LLMResponse(content="Task complete.", finish_reason="stop"),
        ], context_window=100)
        tools = ToolRegistry()
        tools.register(CalculatorTool())
        memory = ConversationMemory()
        compactor = ContextCompactor(llm=llm, memory=memory, micro_rounds=3)

        agent = ReActAgent(llm=llm, tools=tools, memory=memory, compactor=compactor)
        result = await agent.run("Calculate")
        assert result == "Task complete."
