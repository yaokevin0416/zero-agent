import asyncio
from collections.abc import Callable, Awaitable
from typing import Any

from dotenv import load_dotenv

from zero_agent import (
    BashTool,
    CalculatorTool,
    EditFileTool,
    EventHook,
    HookContext,
    HookManager,
    LLMEventType,
    OpenAILLM,
    ReActAgent,
    ReadFileTool,
    SkillRegistry,
    TaskTool,
    TodoWriteTool,
    ToolRegistry,
    WriteFileTool,
)

# Load environment variables from .env file if present
load_dotenv()


class LogUserMessage(EventHook):
    """EventHook: logs the user message at agent start."""

    async def on_event(self, ctx: HookContext) -> None:
        print(f"[agent_start] user prompt: {ctx.input}")


class LogAgentEnd(EventHook):
    """EventHook: logs the final result at agent end."""

    async def on_event(self, ctx: HookContext) -> None:
        print(f"[agent_end] output: {ctx.output}")


class LogToolCall:
    """MiddlewareHook: logs tool invocation start and finish."""

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        tool_name = ctx.state.get("tool_name", "?")
        print(f"[tool_call] {tool_name}: ({ctx.input})")
        result = await next_call(ctx)
        print(f"[tool_call] {tool_name} finished")
        return result


def _make_hooks() -> HookManager:
    """Build a HookManager with example hooks."""

    manager = HookManager()

    manager.register_event("on_user_message", LogUserMessage(), name="log_start")
    manager.register_event("on_user_message_end", LogAgentEnd(), name="log_end")
    manager.register_middleware("on_tool_call", LogToolCall(), name="log_tool")

    return manager


async def main() -> None:
    llm = OpenAILLM()
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    tools.register(BashTool())
    tools.register(EditFileTool())
    tools.register(ReadFileTool())
    tools.register(TodoWriteTool())
    tools.register(WriteFileTool())
    tools.register(TaskTool(llm=llm, tool_registry=tools))

    hook_manager = _make_hooks()
    skill = SkillRegistry()

    agent = ReActAgent(llm=llm, tools=tools, hook_manager=hook_manager, skill_registry=skill)
    async for chunk in agent.stream("main.py实现什么功能"):
        if chunk.event_type == LLMEventType.CONTENT_CHUNK and chunk.content:
            print(chunk.content, end="", flush=True)
        elif chunk.event_type == LLMEventType.REASONING_CHUNK and chunk.reasoning_content:
            print(chunk.reasoning_content, end="", flush=True)
        elif chunk.event_type == LLMEventType.TOOL_RESULT and chunk.tool_result:
            print(f"\n[Tool Result] {chunk.tool_result}", end="", flush=True)
        elif chunk.event_type == LLMEventType.AGENT_ERROR and chunk.error:
            print(f"\n[Agent Error] {chunk.error}", end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
