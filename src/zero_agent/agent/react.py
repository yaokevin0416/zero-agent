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
from zero_agent.hooks.middleware.accumulate import AgentStreamAccumulator
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import LLMEventType, LLMResponse, Message, ToolCall, ToolDefinition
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

    Hook pipelines wrap LLM and tool lifecycle events
    via :class:`HookManager`. Middleware registered on
    ``on_llm_call`` / ``on_tool_call`` can run before and after
    the actual operation via the onion-model pipeline.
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
        self._hook_manager.register_stream(
            "on_llm_stream",
            AgentStreamAccumulator(),
            name="agent_stream_accumulator",
            priority=0,
        )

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
        """Execute a single tool call wrapped in ``on_tool_call`` pipeline."""
        try:
            kwargs = json.loads(tc.arguments)
        except json.JSONDecodeError as exc:
            return Message(role="tool", content=f"Error: invalid JSON in arguments: {exc}", tool_call_id=tc.id)

        tool_name = tc.name
        tool_scope = f"tool:{tool_name}"

        ctx = HookContext(
            run_id=run_id,
            event_name="on_tool_call",
            input=kwargs,
            state={"tool_name": tool_name, "tool_call_id": tc.id},
        )
        try:
            output = await self._hook_manager.dispatch(
                "on_tool_call", ctx,
                lambda c: self.tools.execute(c.state["tool_name"], **c.input),
                scope=tool_scope,
            )
        except AgentInterrupted:
            raise
        except Exception as exc:
            output = f"Error executing tool '{tool_name}': {exc}"

        return Message(role="tool", content=output, tool_call_id=tc.id)

    async def _persist_messages(self, messages: list[Message]) -> None:
        """Persist conversation messages to memory."""
        for msg in messages:
            if msg.role in ("user", "assistant", "tool"):
                await self.memory.add(msg)

    async def _run_agent_end_pipeline(self, run_id: str, prompt: str, result: str) -> str:
        """Run the user_message_end event hooks and return the result."""
        ctx = HookContext(
            run_id=run_id,
            event_name="on_user_message_end",
            input=prompt,
            output=result,
        )
        await self._hook_manager.emit("on_user_message_end", ctx)
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def stream(self, prompt: str) -> AsyncIterator[LLMResponse]:
        """Stream the ReAct loop, yielding intermediate outputs."""
        run_id = str(uuid.uuid4())
        agent_state = AgentState(
            system_prompt=self.system_prompt,
            prompt=prompt,
            agent_id="react_agent",
        )

        ctx = HookContext(
            run_id=run_id,
            event_name="on_user_message",
            input=prompt,
            agent_state=agent_state,
        )
        await self._hook_manager.emit("on_user_message", ctx)

        agent_state.messages = await self._build_messages(agent_state.prompt)

        for _ in range(self.max_iterations):
            ctx = HookContext(
                run_id=run_id,
                event_name="on_llm_stream",
                input=agent_state.messages,
                agent_state=agent_state,
            )
            async for chunk in self._hook_manager.stream(
                "on_llm_stream",
                ctx,
                self.llm.chat_stream(agent_state.messages, tools=self._tool_definitions()),
            ):
                yield chunk

            acc = ctx.state.get("accumulator")
            if acc is None:
                logger.warning(
                    "Accumulator missing from ctx.state — stream pipeline may be misconfigured."
                )
                return
            tool_calls = acc.tool_calls
            accumulated_content = acc.content
            accumulated_reasoning = acc.reasoning

            if not tool_calls:
                agent_state.messages.append(
                    Message(
                        role="assistant",
                        content=accumulated_content or "",
                        reasoning_content=accumulated_reasoning or None,
                    )
                )
                await self._persist_messages(agent_state.messages[1:])
                await self._run_agent_end_pipeline(run_id, prompt, accumulated_content or "")
                return

            agent_state.messages.append(
                Message(
                    role="assistant",
                    content=accumulated_content or "",
                    tool_calls=tool_calls,
                    reasoning_content=accumulated_reasoning or None,
                )
            )

            try:
                for tc in tool_calls:
                    msg = await self._execute_tool_call(tc, run_id)
                    yield LLMResponse(
                        tool_result=msg.content,
                        event_type=LLMEventType.TOOL_RESULT,
                    )
                    agent_state.messages.append(msg)
            except AgentInterrupted as abort:
                yield LLMResponse(
                    error=abort.reason,
                    event_type=LLMEventType.AGENT_ERROR,
                )
                return

        final = "Agent reached maximum iterations without a final answer."
        final = await self._run_agent_end_pipeline(run_id, prompt, final)
        yield LLMResponse(
            error=final,
            event_type=LLMEventType.AGENT_ERROR,
        )
