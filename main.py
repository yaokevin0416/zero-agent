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


def _truncate(text: str, max_len: int) -> str:
    """Truncate text to max_len characters, appending '...' if trimmed."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _make_hooks() -> HookManager:
    """Build a HookManager with example hooks demonstrating all features."""

    manager = HookManager()

    # ---- observer (logging / monitoring) — triggered on agent lifecycle events ----

    @manager.on("agent_start")
    async def log_start(ctx: HookContext):
        print(f"user prompt: {_truncate(ctx.input, 500)}")

    @manager.on("after_tool")
    async def log_tool(ctx: HookContext):
        print(f"{_truncate(ctx.output, 600)}")

    @manager.on("agent_end")
    async def log_end(ctx: HookContext):
        print(f"agent output: {_truncate(ctx.output, 800)}")

    @manager.on("before_tool")
    async def log_tool_before(ctx: HookContext):
        tool_name = ctx.state.get("tool_name", "?")
        print(f"{tool_name}: ({ctx.input})")

    # ---- mutation — modify context fields to influence behavior ----

    @manager.on("before_tool")
    async def sanitize_args(ctx: HookContext):
        """Strip whitespace from expression arguments."""
        if isinstance(ctx.input, dict) and "expression" in ctx.input:
            ctx.input["expression"] = ctx.input["expression"].strip()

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
    await agent.run(
        "请完成以下任务:\n"
        "1. 用一个子 agent 探索当前项目的目录结构，列出 src/ 下所有模块\n"
        "2. 根据探索结果，生成一个 README.md 文件，描述项目结构\n"
        "提示: 使用 task 工具启动子 agent,subagent_type 可选 general 或 explore"
    )


if __name__ == "__main__":
    asyncio.run(main())
