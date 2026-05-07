from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

from zero_agent.agent.base import BaseAgent
from zero_agent.config import settings
from zero_agent.context.compactor import CompactTool, ContextCompactor
from zero_agent.hooks.registry import HookAbort, HookRegistry
from zero_agent.hooks.types import (
    AgentEndContext,
    AgentStartContext,
    Context,
    EventType,
    LLMAfterContext,
    LLMBeforeContext,
    ToolAfterContext,
    ToolBeforeContext,
    ToolErrorContext,
)
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.memory.base import BaseMemory
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.skill.registry import SkillRegistry
from zero_agent.skill.tool import SkillTool
from zero_agent.tool.registry import ToolRegistry

logger = logging.getLogger(__name__)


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
        hooks: HookRegistry | None = None,
        skill_registry: SkillRegistry | None = None,
        compactor: ContextCompactor | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.memory = memory if memory is not None else ConversationMemory()
        self.system_prompt = system_prompt or (
            "You are a helpful assistant. "
            "When you need to use a tool, call it. "
            "When you have the final answer, respond directly."
        )
        if not system_prompt and "todowrite" in self.tools:
            self.system_prompt += (
                "\n\nUse the todowrite tool to plan and track progress on complex tasks."
            )
        working_dir = settings.working_dir
        self.system_prompt += f"\n\nCurrent working directory: {working_dir}"
        if skill_registry is not None and len(skill_registry) > 0:
            index = skill_registry.get_index()
            if index:
                self.system_prompt += f"\n\n{index}"
            self.tools.register(SkillTool(skill_registry))
        self.max_iterations = max_iterations if max_iterations is not None else settings.max_iterations
        self._hooks = hooks
        self._compactor = compactor
        if compactor is not None:
            self.tools.register(CompactTool(compactor))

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

    async def _execute_tool_call(self, tc: ToolCall) -> Message:
        """Execute a single tool call with before/after/error hooks."""
        try:
            kwargs = json.loads(tc.arguments)
        except json.JSONDecodeError as exc:
            return Message(role="tool", content=f"Error: invalid JSON in arguments: {exc}", tool_call_id=tc.id)

        tool_name = tc.name

        if self._hooks and self._hooks.has_hooks(EventType.TOOL_BEFORE):
            ctx = ToolBeforeContext(
                tool_name=tc.name,
                arguments=kwargs,
                tool_call_id=tc.id,
            )
            try:
                await self._hooks.emit(EventType.TOOL_BEFORE, ctx)
            except HookAbort as abort:
                return Message(role="tool", content=abort.reason, tool_call_id=tc.id)
            tool_name = ctx.tool_name
            kwargs = ctx.arguments

        try:
            output = await self.tools.execute(tool_name, **kwargs)
        except Exception as exc:
            if self._hooks and self._hooks.has_hooks(EventType.TOOL_ERROR):
                await self._emit_after(
                    EventType.TOOL_ERROR,
                    ToolErrorContext(
                        tool_name=tool_name,
                        arguments=kwargs,
                        error=exc,
                        tool_call_id=tc.id,
                    ),
                )
            output = f"Error executing tool '{tool_name}': {exc}"
        else:
            if self._hooks and self._hooks.has_hooks(EventType.TOOL_AFTER):
                ctx = ToolAfterContext(
                    tool_name=tool_name,
                    arguments=kwargs,
                    result=output,
                    tool_call_id=tc.id,
                )
                await self._emit_after(EventType.TOOL_AFTER, ctx)
                output = ctx.result

        return Message(role="tool", content=output, tool_call_id=tc.id)

    async def _execute_tool_calls(
        self, tool_calls: list[ToolCall]
    ) -> list[Message]:
        """Execute each tool call and return the corresponding tool messages."""
        results: list[Message] = []
        for tc in tool_calls:
            msg = await self._execute_tool_call(tc)
            results.append(msg)
        return results

    async def _persist_messages(self, messages: list[Message]) -> None:
        """Persist conversation messages to memory."""
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self.memory.add(msg)

    async def _emit_after(self, event: EventType, ctx: Context) -> None:
        """Emit an after-event hook, guarding against HookAbort.

        After-event hooks are observational; raising HookAbort inside one
        is a usage error.  We log a warning and swallow the exception rather
        than crashing the agent loop.
        """
        if self._hooks and self._hooks.has_hooks(event):
            try:
                await self._hooks.emit(event, ctx)
            except HookAbort:
                logger.warning(
                    "HookAbort raised in after-event %s — "
                    "HookAbort should only be used in before-events. "
                    "The abort reason is ignored.",
                    event.value,
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, prompt: str) -> str:
        """Run the ReAct loop and return the final text answer."""
        if self._hooks and self._hooks.has_hooks(EventType.AGENT_START):
            ctx = AgentStartContext(prompt=prompt)
            try:
                await self._hooks.emit(EventType.AGENT_START, ctx)
                prompt = ctx.prompt
            except HookAbort as abort:
                return abort.reason

        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()
        cumulative_tokens = 0
        compaction_occurred = True

        for _ in range(self.max_iterations):
            # Rebuild messages from memory after manual compact
            if compaction_occurred:
                messages = await self._build_messages(prompt)
                compaction_occurred = False

            # ---- Layer 1: Micro Compact ----
            if self._compactor:
                messages = self._compactor.micro_compact(messages)

            if self._hooks and self._hooks.has_hooks(EventType.LLM_BEFORE):
                ctx = LLMBeforeContext(messages=messages)
                try:
                    await self._hooks.emit(EventType.LLM_BEFORE, ctx)
                    messages = ctx.messages
                except HookAbort as abort:
                    assistant_msg = Message(role="assistant", content=abort.reason)
                    messages.append(assistant_msg)
                    await self._persist_messages(messages[1:])
                    result = abort.reason
                    if self._hooks and self._hooks.has_hooks(EventType.AGENT_END):
                        end_ctx = AgentEndContext(prompt=prompt, result=result)
                        await self._emit_after(EventType.AGENT_END, end_ctx)
                        result = end_ctx.result
                    return result

            response: LLMResponse = await self.llm.chat(
                messages, tools=tool_defs
            )

            if response.usage:
                cumulative_tokens += response.usage.prompt_tokens

            # ---- Layer 2: Auto Compact ----
            if self._compactor and await self._compactor.should_auto_compact(
                cumulative_tokens
            ):
                new_msgs, _ = await self._compactor.compact(messages)
                messages = new_msgs
                cumulative_tokens = 0
                continue

            if self._hooks and self._hooks.has_hooks(EventType.LLM_AFTER):
                ctx = LLMAfterContext(messages=messages, response=response)
                await self._emit_after(EventType.LLM_AFTER, ctx)
                response = ctx.response

            # If the LLM produced a final answer (no tool calls), we're done.
            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                    reasoning_content=response.reasoning_content,
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])  # skip system prompt
                result = response.content or ""
                if self._hooks and self._hooks.has_hooks(EventType.AGENT_END):
                    end_ctx = AgentEndContext(prompt=prompt, result=result)
                    await self._emit_after(EventType.AGENT_END, end_ctx)
                    result = end_ctx.result
                return result

            # Append the assistant message (with tool calls) then tool results.
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
                reasoning_content=response.reasoning_content,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls)
            messages.extend(tool_messages)

            # ---- Layer 3: Manual Compact detection ----
            if self._compactor and any(
                tc.name == self._compactor._compact_tool_name
                for tc in (response.tool_calls or [])
            ):
                compaction_occurred = True
                cumulative_tokens = 0

        result = "Agent reached maximum iterations without a final answer."
        if self._hooks and self._hooks.has_hooks(EventType.AGENT_END):
            end_ctx = AgentEndContext(prompt=prompt, result=result)
            await self._emit_after(EventType.AGENT_END, end_ctx)
            result = end_ctx.result
        return result

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the ReAct loop, yielding intermediate outputs."""
        if self._hooks and self._hooks.has_hooks(EventType.AGENT_START):
            ctx = AgentStartContext(prompt=prompt)
            try:
                await self._hooks.emit(EventType.AGENT_START, ctx)
                prompt = ctx.prompt
            except HookAbort as abort:
                yield abort.reason
                return

        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()
        cumulative_tokens = 0
        compaction_occurred = True

        for _ in range(self.max_iterations):
            if compaction_occurred:
                messages = await self._build_messages(prompt)
                compaction_occurred = False

            # ---- Layer 1: Micro Compact ----
            if self._compactor:
                messages = self._compactor.micro_compact(messages)

            if self._hooks and self._hooks.has_hooks(EventType.LLM_BEFORE):
                ctx = LLMBeforeContext(messages=messages)
                try:
                    await self._hooks.emit(EventType.LLM_BEFORE, ctx)
                    messages = ctx.messages
                except HookAbort as abort:
                    yield abort.reason
                    return

            response: LLMResponse = await self.llm.chat(
                messages, tools=tool_defs
            )

            if response.usage:
                cumulative_tokens += response.usage.prompt_tokens

            # ---- Layer 2: Auto Compact ----
            if self._compactor and await self._compactor.should_auto_compact(
                cumulative_tokens
            ):
                new_msgs, _ = await self._compactor.compact(messages)
                messages = new_msgs
                cumulative_tokens = 0
                continue

            if self._hooks and self._hooks.has_hooks(EventType.LLM_AFTER):
                ctx = LLMAfterContext(messages=messages, response=response)
                await self._emit_after(EventType.LLM_AFTER, ctx)
                response = ctx.response

            if response.content:
                yield response.content

            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                    reasoning_content=response.reasoning_content,
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])
                if self._hooks and self._hooks.has_hooks(EventType.AGENT_END):
                    end_ctx = AgentEndContext(prompt=prompt, result=response.content or "")
                    await self._emit_after(EventType.AGENT_END, end_ctx)
                return

            # Execute tools and yield observation.
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
                reasoning_content=response.reasoning_content,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls)
            for tm in tool_messages:
                yield f"\n[Observation] {tm.content}\n"
                messages.append(tm)

            # ---- Layer 3: Manual Compact detection ----
            if self._compactor and any(
                tc.name == self._compactor._compact_tool_name
                for tc in (response.tool_calls or [])
            ):
                compaction_occurred = True
                cumulative_tokens = 0

        final = "Agent reached maximum iterations without a final answer."
        yield f"\n{final}"
        if self._hooks and self._hooks.has_hooks(EventType.AGENT_END):
            await self._emit_after(EventType.AGENT_END, AgentEndContext(prompt=prompt, result=final))
