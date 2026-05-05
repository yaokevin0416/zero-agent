import asyncio

from dotenv import load_dotenv

from zero_agent import (
    BashTool,
    CalculatorTool,
    EditFileTool,
    HookRegistry,
    OpenAILLM,
    ReActAgent,
    ReadFileTool,
    TodoWriteTool,
    ToolRegistry,
    WriteFileTool,
    SkillRegistry,
    TaskTool,
)
from zero_agent.hooks.types import (
    AgentEndContext,
    AgentStartContext,
    EventType,
    ToolAfterContext,
    ToolBeforeContext,
)

# Load environment variables from .env file if present
load_dotenv()


def _truncate(text: str, max_len: int) -> str:
    """Truncate text to max_len characters, appending '...' if trimmed."""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def _make_hooks() -> HookRegistry:
    """Build a HookRegistry with example hooks demonstrating all features."""

    hooks = HookRegistry()

    # ---- observer (logging / monitoring) — triggered on agent lifecycle events ----

    # Event: agent_start — fires when agent.run() is called, before any LLM call.
    # Before-hook: can modify ctx.prompt or raise HookAbort to cancel the run.
    @hooks.on(EventType.AGENT_START)
    async def log_start(ctx: AgentStartContext):
        print(f"user prompt: {_truncate(ctx.prompt, 500)}")

    # Event: tool_after — fires after a tool executes successfully.
    # After-hook: can modify ctx.result to transform the tool output seen by the LLM.
    @hooks.on(EventType.TOOL_AFTER)
    async def log_tool(ctx: ToolAfterContext):
        print(f"{_truncate(ctx.result, 600)}")

    # Event: agent_end — fires when the agent produces a final answer.
    # After-hook: can modify ctx.result, which is read back and returned to the caller.
    @hooks.on(EventType.AGENT_END)
    async def log_end(ctx: AgentEndContext):
        print(f"agent output: {_truncate(ctx.result, 800)}")

    # Event: tool_before — fires before each tool execution.
    # Before-hook: can modify ctx.arguments, ctx.tool_name, or raise HookAbort to skip.
    @hooks.on(EventType.TOOL_BEFORE)
    async def log_tool_before(ctx: ToolBeforeContext):
        print(f"{ctx.tool_name}: ({ctx.arguments})")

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
    #
    # Event: llm_before — fires before each LLM chat completion.
    # Before-hook: can modify ctx.messages or raise HookAbort to skip the LLM call.
    # from zero_agent import HookAbort
    # @hooks.on(EventType.LLM_BEFORE)
    # async def guard_content_length(ctx: LLMBeforeContext):
    #     if len(ctx.messages) > 50:
    #         raise HookAbort("Conversation too long, stopping early.")

    return hooks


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

    hooks = _make_hooks()
    skill = SkillRegistry()

    agent = ReActAgent(llm=llm, tools=tools, hooks=hooks, skill_registry=skill)
    result = await agent.run(
        "请完成以下任务:\n"
        "1. 用一个子 agent 探索当前项目的目录结构，列出 src/ 下所有模块\n"
        "2. 根据探索结果，生成一个 README.md 文件，描述项目结构\n"
        "提示: 使用 task 工具启动子 agent,subagent_type 可选 general 或 explore"
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
