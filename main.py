import asyncio
from collections.abc import Callable, Awaitable
from typing import Any

from dotenv import load_dotenv

from zero_agent import (
    BashTool,
    CalculatorTool,
    EditFileTool,
    HookContext,
    HookManager,
    MiddlewareHook,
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


class LogUserMessage:
    """MiddlewareHook: logs the user message at agent start."""

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        print(f"[agent_start] user prompt: {ctx.input}")
        return await next_call(ctx)


class LogAgentEnd:
    """MiddlewareHook: logs the final result at agent end."""

    async def handle(
        self,
        ctx: HookContext,
        next_call: Callable[[HookContext], Awaitable[Any]],
    ) -> Any:
        result = await next_call(ctx)
        print(f"[agent_end] output {len(str(result))}")
        return result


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
    """Build a HookManager with example hooks demonstrating all features."""

    manager = HookManager()

    manager.register_middleware("on_user_message", LogUserMessage(), name="log_start")
    manager.register_middleware("on_agent_end", LogAgentEnd(), name="log_end")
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
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
