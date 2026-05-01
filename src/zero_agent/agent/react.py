from __future__ import annotations

import json
from collections.abc import AsyncIterator

from zero_agent.agent.base import BaseAgent
from zero_agent.config import settings
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.memory.base import BaseMemory
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.tool.registry import ToolRegistry


class ReActAgent(BaseAgent):
    """Agent that implements the ReAct (Reasoning + Acting) pattern.

    The agent runs a Thought → Action → Observation loop:
    1. **Thought**: The LLM decides what to do (possibly calling a tool).
    2. **Action**: If a tool call is requested, execute it.
    3. **Observation**: Feed the tool result back to the LLM.
    4. Repeat until the LLM produces a final answer (no tool call).
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry | None = None,
        memory: BaseMemory | None = None,
        system_prompt: str | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.memory = memory if memory is not None else ConversationMemory()
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. "
            "When you need to use a tool, call it. "
            "When you have the final answer, respond directly."
        )
        self.max_iterations = max_iterations if max_iterations is not None else settings.max_iterations

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _build_messages(self, user_input: str) -> list[Message]:
        """Construct the initial message list from memory + new input."""
        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
        ]
        history = await self.memory.get()
        for msg in history:
            if msg.role in ("user", "assistant", "tool"):
                messages.append(msg)
        messages.append(Message(role="user", content=user_input))
        return messages

    def _tool_definitions(self) -> list[ToolDefinition] | None:
        """Return tool definitions for the LLM, or None if no tools."""
        defs = self.tools.get_definitions()
        return defs if defs else None

    async def _execute_tool_calls(
        self, tool_calls: list[ToolCall]
    ) -> list[Message]:
        """Execute each tool call and return the corresponding tool messages."""
        results: list[Message] = []
        for tc in tool_calls:
            try:
                kwargs = json.loads(tc.arguments)
                output = await self.tools.execute(tc.name, **kwargs)
            except Exception as exc:
                output = f"Error executing tool '{tc.name}': {exc}"
            results.append(
                Message(role="tool", content=output, tool_call_id=tc.id)
            )
        return results

    async def _persist_messages(self, messages: list[Message]) -> None:
        """Persist conversation messages to memory."""
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self.memory.add(msg)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, prompt: str) -> str:
        """Run the ReAct loop and return the final text answer."""
        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()

        for _ in range(self.max_iterations):
            response: LLMResponse = await self.llm.chat(
                messages, tools=tool_defs
            )

            # If the LLM produced a final answer (no tool calls), we're done.
            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])  # skip system prompt
                return response.content or ""

            # Append the assistant message (with tool calls) then tool results.
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls)
            messages.extend(tool_messages)

        return "Agent reached maximum iterations without a final answer."

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the ReAct loop, yielding intermediate outputs."""
        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()

        for _ in range(self.max_iterations):
            response: LLMResponse = await self.llm.chat(
                messages, tools=tool_defs
            )

            if response.content:
                yield response.content

            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])
                return

            # Execute tools and yield observation.
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls)
            for tm in tool_messages:
                yield f"\n[Observation] {tm.content}\n"
                messages.append(tm)

        yield "\nAgent reached maximum iterations without a final answer."