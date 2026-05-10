from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator

from zero_agent.agent.base import BaseAgent
from zero_agent.config import settings
from zero_agent.hooks.agent_state import AgentState
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import AgentInterrupted
from zero_agent.hooks.manager import HookManager
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMResponse, Message, ToolCall, ToolDefinition
from zero_agent.memory.base import BaseMemory
from zero_agent.memory.conversation import ConversationMemory
from zero_agent.skill.registry import SkillRegistry
from zero_agent.skill.tool import SkillTool
from zero_agent.tool.registry import ToolRegistry

logger = logging.getLogger(__name__)


async def _identity(ctx: HookContext):
    """Pipeline final-handler: return ``ctx.output`` unchanged."""
    return ctx.output


async def _return_input(ctx: HookContext):
    """Pipeline final-handler: return ``ctx.input`` unchanged."""
    return ctx.input


class ReActAgent(BaseAgent):
    """Agent that implements the ReAct (Reasoning + Acting) pattern.

    The agent runs a Thought → Action → Observation loop:
    1. **Thought**: The LLM decides what to do (possibly calling a tool).
    2. **Action**: If a tool call is requested, execute it.
    3. **Observation**: Feed the tool result back to the LLM.
    4. Repeat until the LLM produces a final answer (no tool call).

    Hook pipelines wrap LLM and tool lifecycle events (before/after)
    via :class:`HookManager`.
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry | None = None,
        memory: BaseMemory | None = None,
        system_prompt: str | None = None,
        max_iterations: int | None = None,
        hook_manager: HookManager | None = None,
        skill_registry: SkillRegistry | None = None,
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
        self._hook_manager = hook_manager or HookManager()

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

    async def _execute_tool_call(self, tc: ToolCall, run_id: str) -> Message:
        """Execute a single tool call wrapped in before/after/error pipelines."""
        try:
            kwargs = json.loads(tc.arguments)
        except json.JSONDecodeError as exc:
            return Message(role="tool", content=f"Error: invalid JSON in arguments: {exc}", tool_call_id=tc.id)

        tool_name = tc.name
        tool_scope = f"tool:{tool_name}"

        ctx = HookContext(
            agent_id="react_agent",
            run_id=run_id,
            event_name="before_tool",
            input=kwargs,
            state={"tool_name": tool_name, "tool_call_id": tc.id},
        )
        pipeline = self._hook_manager.build_pipeline("before_tool", scope=tool_scope)
        try:
            output = await pipeline.run(
                ctx,
                lambda c: self.tools.execute(c.state["tool_name"], **c.input),
            )
        except AgentInterrupted as abort:
            return Message(role="tool", content=abort.reason, tool_call_id=tc.id)
        except Exception as exc:
            error_msg = f"Error executing tool '{tool_name}': {exc}"
            ctx.event_name = "tool_error"
            ctx.output = error_msg
            ctx.state["error"] = exc
            await self._run_after_pipeline("tool_error", ctx, scope=tool_scope)
            output = ctx.output
        else:
            ctx.event_name = "after_tool"
            ctx.output = output
            await self._run_after_pipeline("after_tool", ctx, scope=tool_scope)
            output = ctx.output

        return Message(role="tool", content=output, tool_call_id=tc.id)

    async def _persist_messages(self, messages: list[Message]) -> None:
        """Persist conversation messages to memory."""
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self.memory.add(msg)

    async def _run_after_pipeline(
        self, event: str, ctx: HookContext, *, scope: str | None = None
    ) -> None:
        """Run an after-event pipeline, swallowing AgentInterrupted."""
        pipeline = self._hook_manager.build_pipeline(event, scope=scope)
        try:
            await pipeline.run(ctx, _identity)
        except AgentInterrupted:
            logger.warning(
                "AgentInterrupted raised in %s — "
                "AgentInterrupted should only be used in before-events. "
                "The abort reason is ignored.",
                event,
            )

    async def _run_agent_end_pipeline(self, run_id: str, prompt: str, result: str) -> str:
        """Run the agent_end pipeline and return the (possibly modified) result."""
        ctx = HookContext(
            agent_id="react_agent",
            run_id=run_id,
            event_name="on_agent_end",
            input=prompt,
            output=result,
        )
        pipeline = self._hook_manager.build_pipeline("on_agent_end")
        try:
            updated = await pipeline.run(ctx, _identity)
            return updated
        except AgentInterrupted:
            logger.warning("AgentInterrupted raised in agent_end — ignored.")
            return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the ReAct loop, yielding intermediate outputs."""
        run_id = str(uuid.uuid4())
        agent_state = AgentState(
            system_prompt=self.system_prompt,
            prompt=prompt,
            run_id=run_id,
        )

        # ---- on_user_message pipeline ----
        ctx = HookContext(
            agent_id="react_agent",
            run_id=run_id,
            event_name="on_user_message",
            input=prompt,
            agent_state=agent_state,
        )
        pipeline = self._hook_manager.build_pipeline("on_user_message")
        try:
            prompt = await pipeline.run(ctx, _return_input)
            agent_state.prompt = prompt
        except AgentInterrupted as abort:
            yield abort.reason
            return

        agent_state.messages = await self._build_messages(agent_state.prompt)
        tool_defs = self._tool_definitions()

        for _ in range(self.max_iterations):
            # ---- before_llm pipeline (message modification only) ----
            ctx = HookContext(
                agent_id="react_agent",
                run_id=run_id,
                event_name="before_llm",
                input=agent_state.messages,
                agent_state=agent_state,
            )
            pipeline = self._hook_manager.build_pipeline("before_llm")
            try:
                messages = await pipeline.run(ctx, _return_input)
            except AgentInterrupted as abort:
                yield abort.reason
                return

            # ---- Streaming LLM call ----
            accumulated_parts: list[str] = []
            accumulated_reasoning_parts: list[str] = []
            tool_calls: list[ToolCall] | None = None
            finish_reason = ""
            usage = None
            reasoning_active = False

            async for chunk in self.llm.chat_stream(messages, tools=tool_defs):
                if self._hook_manager.has_hooks("on_llm_chunk"):
                    chunk_ctx = HookContext(
                        agent_id="react_agent",
                        run_id=run_id,
                        event_name="on_llm_chunk",
                        input=agent_state.messages,
                        output=chunk,
                        agent_state=agent_state,
                    )
                    chunk_pipeline = self._hook_manager.build_pipeline("on_llm_chunk")
                    try:
                        updated = await chunk_pipeline.run(chunk_ctx, _identity)
                        chunk = updated
                    except AgentInterrupted:
                        continue

                if chunk.reasoning_content:
                    if not reasoning_active:
                        yield "[Thinking]\n"
                        reasoning_active = True
                    yield chunk.reasoning_content
                    accumulated_reasoning_parts.append(chunk.reasoning_content)

                if chunk.content:
                    if reasoning_active:
                        yield "\n[/Thinking]\n"
                        reasoning_active = False
                    yield chunk.content
                    accumulated_parts.append(chunk.content)

                if chunk.tool_calls:
                    if reasoning_active:
                        yield "\n[/Thinking]\n"
                        reasoning_active = False
                    tool_calls = chunk.tool_calls

                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
                if chunk.usage:
                    usage = chunk.usage

            if reasoning_active:
                yield "\n[/Thinking]\n"

            accumulated_reasoning = "".join(accumulated_reasoning_parts)
            accumulated_content = "".join(accumulated_parts)

            response = LLMResponse(
                content=accumulated_content or None,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                reasoning_content=accumulated_reasoning or None,
            )

            # ---- after_llm pipeline ----
            ctx = HookContext(
                agent_id="react_agent",
                run_id=run_id,
                event_name="after_llm",
                input=agent_state.messages,
                output=response,
                agent_state=agent_state,
            )
            pipeline = self._hook_manager.build_pipeline("after_llm")
            try:
                updated = await pipeline.run(ctx, _identity)
                response = updated
            except AgentInterrupted:
                logger.warning("AgentInterrupted raised in after_llm — ignored.")

            if not response.tool_calls:
                agent_state.messages.append(
                    Message(
                        role="assistant",
                        content=response.content or "",
                        reasoning_content=response.reasoning_content,
                    )
                )
                await self._persist_messages(agent_state.messages[1:])
                await self._run_agent_end_pipeline(run_id, prompt, response.content or "")
                return

            agent_state.messages.append(
                Message(
                    role="assistant",
                    content=response.content or "",
                    tool_calls=response.tool_calls,
                    reasoning_content=response.reasoning_content,
                )
            )

            for tc in response.tool_calls:
                msg = await self._execute_tool_call(tc, run_id)
                yield f"\n[Observation] {msg.content}\n"
                agent_state.messages.append(msg)

        final = "Agent reached maximum iterations without a final answer."
        final = await self._run_agent_end_pipeline(run_id, prompt, final)
        yield f"\n{final}"
