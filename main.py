import asyncio
import os

from dotenv import load_dotenv

from zero_agent import (
    CalculatorTool,
    HookAbort,
    HookRegistry,
    OpenAILLM,
    ReActAgent,
    ToolRegistry,
)
from zero_agent.hooks.types import (
    AgentEndContext,
    AgentStartContext,
    EventType,
    LLMAfterContext,
    LLMBeforeContext,
    ToolAfterContext,
    ToolBeforeContext,
    ToolErrorContext,
)

# Load environment variables from .env file if present
load_dotenv()


def _make_hooks() -> HookRegistry:
    """Build a HookRegistry with example hooks demonstrating all features."""

    hooks = HookRegistry()

    # ---- observer (logging / monitoring) — triggered on agent lifecycle events ----

    # Event: agent_start — fires when agent.run() is called, before any LLM call.
    # Before-hook: can modify ctx.prompt or raise HookAbort to cancel the run.
    @hooks.on(EventType.AGENT_START)
    async def log_start(ctx: AgentStartContext):
        print(f"[hook] agent_start: prompt={ctx.prompt[:50]}...")

    # Event: llm_after — fires after each LLM chat completion.
    # After-hook: can modify ctx.response to override the LLM output.
    @hooks.on(EventType.LLM_AFTER)
    async def log_llm(ctx: LLMAfterContext):
        content = ctx.response.content or ""
        print(f"[hook] llm_after: {len(content)} chars, "
              f"tool_calls={len(ctx.response.tool_calls or [])}")

    # Event: tool_after — fires after a tool executes successfully.
    # After-hook: can modify ctx.result to transform the tool output seen by the LLM.
    @hooks.on(EventType.TOOL_AFTER)
    async def log_tool(ctx: ToolAfterContext):
        print(f"[hook] tool_after: '{ctx.tool_name}' => {ctx.result[:60]}")

    # Event: agent_end — fires when the agent produces a final answer.
    # After-hook: can modify ctx.result, which is read back and returned to the caller.
    @hooks.on(EventType.AGENT_END)
    async def log_end(ctx: AgentEndContext):
        print(f"[hook] agent_end: {ctx.result[:80]}")

    # Event: tool_before — fires before each tool execution.
    # Before-hook: can modify ctx.arguments, ctx.tool_name, or raise HookAbort to skip.
    @hooks.on(EventType.TOOL_BEFORE)
    async def log_tool_before(ctx: ToolBeforeContext):
        print(f"[hook] tool_before: {ctx.tool_name}({ctx.arguments})")

    # ---- mutation — modify context fields to influence behavior ----

    # Event: tool_before — fires before each tool execution.
    # Before-hook: can modify ctx.arguments, ctx.tool_name, or raise HookAbort to skip.
    @hooks.on(EventType.TOOL_BEFORE)
    async def sanitize_args(ctx: ToolBeforeContext):
        """Strip whitespace from expression arguments."""
        if "expression" in ctx.arguments:
            ctx.arguments["expression"] = ctx.arguments["expression"].strip()

    # ---- HookAbort — cancel an action in a before-hook ----
    # Uncomment to try: raises HookAbort when messages exceed threshold,
    # returning the reason string as the agent's final answer.

    # Event: llm_before — fires before each LLM chat completion.
    # Before-hook: can modify ctx.messages or raise HookAbort to skip the LLM call.
    # @hooks.on(EventType.LLM_BEFORE)
    # async def guard_content_length(ctx: LLMBeforeContext):
    #     if len(ctx.messages) > 50:
    #         raise HookAbort("Conversation too long, stopping early.")

    return hooks


async def main() -> None:
    llm = OpenAILLM()
    tools = ToolRegistry()
    tools.register(CalculatorTool())

    hooks = _make_hooks()

    agent = ReActAgent(llm=llm, tools=tools, hooks=hooks)
    result = await agent.run("What is 123 * 456?")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())