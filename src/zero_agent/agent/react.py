from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator

from zero_agent.agent.base import BaseAgent
from zero_agent.config import settings
from zero_agent.context.compactor import ContextCompactor
from zero_agent.hooks.context import HookContext
from zero_agent.hooks.exceptions import HookAbort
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
        self._hook_manager = hook_manager
        self._compactor = compactor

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

        if self._hook_manager and self._hook_manager.has_hooks("before_tool", scope=tool_scope):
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
            except HookAbort as abort:
                return Message(role="tool", content=abort.reason, tool_call_id=tc.id)
            except Exception as exc:
                error_msg = f"Error executing tool '{tool_name}': {exc}"
                if self._hook_manager and self._hook_manager.has_hooks("tool_error", scope=tool_scope):
                    ctx.event_name = "tool_error"
                    ctx.output = error_msg
                    ctx.state["error"] = exc
                    await self._run_after_pipeline("tool_error", ctx, scope=tool_scope)
                    output = ctx.output
                else:
                    output = error_msg
            else:
                if self._hook_manager.has_hooks("after_tool", scope=tool_scope):
                    ctx.event_name = "after_tool"
                    ctx.output = output
                    await self._run_after_pipeline("after_tool", ctx, scope=tool_scope)
                    output = ctx.output
        else:
            try:
                output = await self.tools.execute(tool_name, **kwargs)
            except Exception as exc:
                error_msg = f"Error executing tool '{tool_name}': {exc}"
                if self._hook_manager and self._hook_manager.has_hooks("tool_error", scope=tool_scope):
                    ctx = HookContext(
                        agent_id="react_agent",
                        run_id=run_id,
                        event_name="tool_error",
                        input={"tool_name": tool_name, "tool_call_id": tc.id},
                        output=error_msg,
                        state={"tool_name": tool_name, "error": exc},
                    )
                    await self._run_after_pipeline("tool_error", ctx, scope=tool_scope)
                    output = ctx.output
                else:
                    output = error_msg
            else:
                if self._hook_manager and self._hook_manager.has_hooks("after_tool", scope=tool_scope):
                    ctx = HookContext(
                        agent_id="react_agent",
                        run_id=run_id,
                        event_name="after_tool",
                        output=output,
                        state={"tool_name": tool_name, "tool_call_id": tc.id},
                    )
                    await self._run_after_pipeline("after_tool", ctx, scope=tool_scope)
                    output = ctx.output

        return Message(role="tool", content=output, tool_call_id=tc.id)

    async def _execute_tool_calls(
        self, tool_calls: list[ToolCall], run_id: str
    ) -> list[Message]:
        """Execute each tool call and return the corresponding tool messages."""
        results: list[Message] = []
        for tc in tool_calls:
            msg = await self._execute_tool_call(tc, run_id)
            results.append(msg)
        return results

    async def _persist_messages(self, messages: list[Message]) -> None:
        """Persist conversation messages to memory."""
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self.memory.add(msg)

    async def _run_after_pipeline(
        self, event: str, ctx: HookContext, *, scope: str | None = None
    ) -> None:
        """Emit an after-event pipeline, swallowing HookAbort.

        After-event hooks are observational — raising HookAbort inside one
        is a usage error.  We log a warning and swallow it.
        """
        if not self._hook_manager or not self._hook_manager.has_hooks(event, scope=scope):
            return
        pipeline = self._hook_manager.build_pipeline(event, scope=scope)
        try:
            await pipeline.run(ctx, _identity)
        except HookAbort:
            logger.warning(
                "HookAbort raised in %s — "
                "HookAbort should only be used in before-events. "
                "The abort reason is ignored.",
                event,
            )

    async def _run_agent_end_pipeline(self, run_id: str, prompt: str, result: str) -> str:
        """Run the agent_end pipeline and return the (possibly modified) result."""
        if not self._hook_manager or not self._hook_manager.has_hooks("agent_end"):
            return result
        ctx = HookContext(
            agent_id="react_agent",
            run_id=run_id,
            event_name="agent_end",
            input=prompt,
            output=result,
        )
        pipeline = self._hook_manager.build_pipeline("agent_end")
        try:
            updated = await pipeline.run(ctx, _identity)
            return updated
        except HookAbort:
            logger.warning("HookAbort raised in agent_end — ignored.")
            return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, prompt: str) -> str:
        """Run the ReAct loop and return the final text answer."""
        run_id = str(uuid.uuid4())

        # ---- agent_start pipeline ----
        if self._hook_manager and self._hook_manager.has_hooks("agent_start"):
            ctx = HookContext(
                agent_id="react_agent",
                run_id=run_id,
                event_name="agent_start",
                input=prompt,
            )
            pipeline = self._hook_manager.build_pipeline("agent_start")
            try:
                prompt = await pipeline.run(ctx, _return_input)
            except HookAbort as abort:
                return abort.reason

        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()

        for _ in range(self.max_iterations):
            # ---- Layer 1 + 2: Micro Compact + Summary Compact ----
            if self._compactor and await self._compactor.should_compact(
                messages
            ):
                messages = self._compactor.micro_compact(messages)
                if await self._compactor.should_compact(messages):
                    messages, _ = await self._compactor.summary_compact(messages)
                    messages = [
                        Message(role="system", content=self.system_prompt),
                        *messages,
                        Message(role="user", content=prompt),
                    ]

            # ---- before_llm pipeline ----
            if self._hook_manager and self._hook_manager.has_hooks("before_llm"):
                ctx = HookContext(
                    agent_id="react_agent",
                    run_id=run_id,
                    event_name="before_llm",
                    input=messages,
                )
                pipeline = self._hook_manager.build_pipeline("before_llm")
                try:
                    response = await pipeline.run(
                        ctx,
                        lambda c: self.llm.chat(c.input, tools=tool_defs),
                    )
                except HookAbort as abort:
                    assistant_msg = Message(role="assistant", content=abort.reason)
                    messages.append(assistant_msg)
                    await self._persist_messages(messages[1:])
                    result = abort.reason
                    result = await self._run_agent_end_pipeline(run_id, prompt, result)
                    return result
            else:
                response: LLMResponse = await self.llm.chat(
                    messages, tools=tool_defs
                )

            # ---- after_llm pipeline ----
            if self._hook_manager and self._hook_manager.has_hooks("after_llm"):
                ctx = HookContext(
                    agent_id="react_agent",
                    run_id=run_id,
                    event_name="after_llm",
                    input=messages,
                    output=response,
                )
                pipeline = self._hook_manager.build_pipeline("after_llm")
                try:
                    updated = await pipeline.run(ctx, _identity)
                    response = updated
                except HookAbort:
                    logger.warning("HookAbort raised in after_llm — ignored.")

            # ---- No tool calls → final answer ----
            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                    reasoning_content=response.reasoning_content,
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])  # skip system prompt
                result = response.content or ""
                result = await self._run_agent_end_pipeline(run_id, prompt, result)
                return result

            # ---- Tool execution ----
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
                reasoning_content=response.reasoning_content,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls, run_id)
            messages.extend(tool_messages)

        result = "Agent reached maximum iterations without a final answer."
        result = await self._run_agent_end_pipeline(run_id, prompt, result)
        return result

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Stream the ReAct loop, yielding intermediate outputs."""
        run_id = str(uuid.uuid4())

        # ---- agent_start pipeline ----
        if self._hook_manager and self._hook_manager.has_hooks("agent_start"):
            ctx = HookContext(
                agent_id="react_agent",
                run_id=run_id,
                event_name="agent_start",
                input=prompt,
            )
            pipeline = self._hook_manager.build_pipeline("agent_start")
            try:
                prompt = await pipeline.run(ctx, _return_input)
            except HookAbort as abort:
                yield abort.reason
                return

        messages = await self._build_messages(prompt)
        tool_defs = self._tool_definitions()

        for _ in range(self.max_iterations):
            # ---- Layer 1 + 2: Micro Compact + Summary Compact ----
            if self._compactor and await self._compactor.should_compact(
                messages
            ):
                messages = self._compactor.micro_compact(messages)
                if await self._compactor.should_compact(messages):
                    messages, _ = await self._compactor.summary_compact(messages)
                    messages = [
                        Message(role="system", content=self.system_prompt),
                        *messages,
                        Message(role="user", content=prompt),
                    ]

            # ---- before_llm pipeline ----
            if self._hook_manager and self._hook_manager.has_hooks("before_llm"):
                ctx = HookContext(
                    agent_id="react_agent",
                    run_id=run_id,
                    event_name="before_llm",
                    input=messages,
                )
                pipeline = self._hook_manager.build_pipeline("before_llm")
                try:
                    response = await pipeline.run(
                        ctx,
                        lambda c: self.llm.chat(c.input, tools=tool_defs),
                    )
                except HookAbort as abort:
                    yield abort.reason
                    return
            else:
                response: LLMResponse = await self.llm.chat(
                    messages, tools=tool_defs
                )

            # ---- after_llm pipeline ----
            if self._hook_manager and self._hook_manager.has_hooks("after_llm"):
                ctx = HookContext(
                    agent_id="react_agent",
                    run_id=run_id,
                    event_name="after_llm",
                    input=messages,
                    output=response,
                )
                pipeline = self._hook_manager.build_pipeline("after_llm")
                try:
                    updated = await pipeline.run(ctx, _identity)
                    response = updated
                except HookAbort:
                    logger.warning("HookAbort raised in after_llm — ignored.")

            if response.content:
                if self._hook_manager and self._hook_manager.has_hooks("on_llm_chunk"):
                    chunk_ctx = HookContext(
                        agent_id="react_agent",
                        run_id=run_id,
                        event_name="on_llm_chunk",
                        input=messages,
                        output=response,
                    )
                    pipeline = self._hook_manager.build_pipeline("on_llm_chunk")
                    try:
                        result = await pipeline.run(chunk_ctx, _identity)
                        chunk_text = result.content if hasattr(result, "content") else result
                        yield chunk_text or ""
                    except HookAbort:
                        logger.warning("HookAbort raised in on_llm_chunk — ignored.")
                        yield response.content
                else:
                    yield response.content

            if not response.tool_calls:
                assistant_msg = Message(
                    role="assistant",
                    content=response.content or "",
                    reasoning_content=response.reasoning_content,
                )
                messages.append(assistant_msg)
                await self._persist_messages(messages[1:])
                await self._run_agent_end_pipeline(
                    run_id, prompt, response.content or ""
                )
                return

            # Execute tools and yield observation.
            assistant_msg = Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
                reasoning_content=response.reasoning_content,
            )
            messages.append(assistant_msg)

            tool_messages = await self._execute_tool_calls(response.tool_calls, run_id)
            for tm in tool_messages:
                yield f"\n[Observation] {tm.content}\n"
                messages.append(tm)

        final = "Agent reached maximum iterations without a final answer."
        yield f"\n{final}"
        await self._run_agent_end_pipeline(run_id, prompt, final)
