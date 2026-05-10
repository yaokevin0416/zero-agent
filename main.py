import asyncio

from dotenv import load_dotenv

from zero_agent import (
    BashTool,
    CalculatorTool,
    EditFileTool,
    HookContext,
    HookManager,
    OpenAILLM,
    ReActAgent,
    ReadFileTool,
    TodoWriteTool,
    ToolRegistry,
    WriteFileTool,
    SkillRegistry,
    TaskTool,
)

# Load environment variables from .env file if present
load_dotenv()

def _make_hooks() -> HookManager:
    """Build a HookManager with example hooks demonstrating all features."""

    manager = HookManager()

    # ---- observer (logging / monitoring) — triggered on agent lifecycle events ----

    @manager.on("on_user_message")
    async def log_start(ctx: HookContext):
        print(f"[agent_start] user prompt: {ctx.input}")

    @manager.on("on_agent_end")
    async def log_end(ctx: HookContext):
        print(f"[agent_end] output {len(ctx.output)}")

    @manager.on("before_tool")
    async def log_tool_before(ctx: HookContext):
        tool_name = ctx.state.get("tool_name", "?")
        print(f"[before_tool] {tool_name}: ({ctx.input})")

    @manager.on("after_tool")
    async def log_tool(ctx: HookContext):
        tool_name = ctx.state.get("tool_name", "?")
        print(f"[after_tool] {tool_name} finished")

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
