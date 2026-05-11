# zero-agent

An extensible AI Agent framework for Python with async-first design.

## Features

- **ReAct Pattern**: Thought → Action → Observation loop for tool-using agents
- **Async-First**: Built on `asyncio` for concurrent tool execution
- **Extensible**: Clean abstractions for agents, LLMs, tools, skills, hooks, and memory
- **Type-Safe**: Full type annotations with Python 3.13+
- **Tested**: 22+ unit tests with pytest

## Quick Start

### Installation

```bash
uv sync
```

### Configuration

Copy `.env.example` to `.env` and set your API key:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
MAX_ITERATIONS=10
```

### Basic Usage

```python
import asyncio
from zero_agent import CalculatorTool, OpenAILLM, ReActAgent, ToolRegistry

async def main():
    llm = OpenAILLM()
    tools = ToolRegistry()
    tools.register(CalculatorTool())
    
    agent = ReActAgent(llm=llm, tools=tools)
    result = await agent.run("What is 123 * 456?")
    print(result)

asyncio.run(main())
```

## Project Structure

```
zero-agent/
├── main.py                              # 主入口/演示脚本
├── pyproject.toml                       # 项目元数据与依赖声明
├── CLAUDE.md                            # Claude AI 辅助配置文件
├── README.md                            # 项目说明文档（本文件）
├── .env                                 # 环境变量文件（含 API Key）
├── .env.example                         # 环境变量示例
├── uv.lock                              # uv 包管理器锁文件
│
├── src/
│   └── zero_agent/                      # 主包
│       ├── __init__.py                  # 包入口，导出所有公开 API
│       ├── config.py                    # 全局配置（Settings dataclass）
│       │
│       ├── agent/                       # Agent 核心模块
│       │   ├── __init__.py              # 导出 BaseAgent, ReActAgent, SubAgent 等
│       │   ├── base.py                  # BaseAgent 抽象基类（run / stream 接口）
│       │   ├── react.py                 # ReActAgent — ReAct 循环（思考→行动→观察）
│       │   ├── subagent.py              # SubAgent/Scope — 子 Agent 定义
│       │   ├── loader.py                # SubAgentLoader — 从 YAML 加载子 Agent
│       │   ├── registry.py              # AgentRegistry — Agent 注册与发现
│       │   └── task.py                  # TaskTool — 任务拆分与委托
│       │
│       ├── hooks/                       # 钩子/中间件系统（事件驱动）
│       │   ├── __init__.py              # 导出所有 Hook 相关类
│       │   ├── base.py                  # MiddlewareHook / HookRegistration 基类
│       │   ├── context.py               # HookContext — 钩子上下文
│       │   ├── agent_state.py           # AgentState — 运行时状态快照
│       │   ├── exceptions.py            # HookAbort / AgentInterrupted 异常
│       │   ├── manager.py               # HookManager — 钩子管理器
│       │   ├── middleware_pipeline.py    # MiddlewarePipeline — 中间件执行管道
│       │   ├── policies.py              # HookErrorPolicy — 错误处理策略
│       │   ├── scopes.py                # match_scope — 作用域匹配（支持 glob）
│       │   └── middleware/              # 内置中间件实现
│       │       ├── __init__.py
│       │       ├── compaction.py        # 上下文压缩（token 超限时自动精简）
│       │       ├── interrupt.py         # 中断处理
│       │       ├── logging.py           # 日志记录
│       │       ├── metrics.py           # 指标收集
│       │       ├── retry.py             # 重试机制
│       │       └── tracing.py           # 调用链追踪
│       │
│       ├── llm/                         # 大语言模型抽象层
│       │   ├── __init__.py              # 导出 BaseLLM, OpenAILLM, 数据类型
│       │   ├── base.py                  # BaseLLM 抽象基类（chat / chat_stream）
│       │   ├── openai.py                # OpenAILLM — OpenAI API 实现
│       │   └── types.py                 # Message, ToolCall, Usage 等数据类型
│       │
│       ├── memory/                      # 对话记忆模块
│       │   ├── __init__.py              # 导出 BaseMemory, ConversationMemory
│       │   ├── base.py                  # BaseMemory 抽象基类（add / get / clear）
│       │   └── conversation.py          # ConversationMemory — 基于内存的对话历史
│       │
│       ├── skill/                       # 技能模块
│       │   ├── __init__.py              # 导出 Scope, Skill, SkillLoader 等
│       │   ├── base.py                  # Skill / SkillLoader — 技能定义与 YAML 加载
│       │   ├── registry.py              # SkillRegistry — 技能注册与发现
│       │   └── tool.py                  # SkillTool — 技能→工具的适配器（渐进式披露）
│       │
│       └── tool/                        # 工具模块
│           ├── __init__.py              # 导出 BaseTool, ToolRegistry
│           ├── base.py                  # BaseTool 抽象基类
│           ├── registry.py              # ToolRegistry — 工具注册中心
│           └── builtin/                 # 内置工具集
│               ├── __init__.py
│               ├── _file_tool.py         # FileToolMixin — 文件操作混入基类
│               ├── bash_tool.py          # BashTool — 安全执行 Bash 命令
│               ├── calculator.py         # CalculatorTool — 数学计算
│               ├── edit_file.py          # EditFileTool — 基于 diff 的文件编辑
│               ├── read_file.py          # ReadFileTool — 读取文件内容
│               ├── todowrite.py          # TodoWriteTool — 待办/笔记写入
│               └── write_file.py         # WriteFileTool — 写入文件
│
└── tests/                               # 测试目录
    ├── __init__.py
    ├── test_agent.py
    ├── test_agent_registry.py
    ├── test_bash_tool.py
    ├── test_context_compactor.py
    ├── test_edit_file.py
    ├── test_hooks.py
    ├── test_memory.py
    ├── test_read_file.py
    ├── test_skill.py
    ├── test_task.py
    ├── test_todowrite.py
    ├── test_tool.py
    └── test_write_file.py
```

## Architecture

### Six Core Abstractions

| Layer | Base Class | Description |
|-------|-----------|-------------|
| **Agent** | `BaseAgent` | Agent 基类，定义运行循环和工具调用逻辑 |
| **LLM** | `BaseLLM` | 大语言模型接口，支持 OpenAI 等 Provider |
| **Tool** | `BaseTool` | 工具基类，Agent 可调用的外部能力 |
| **Skill** | `Skill` | 技能基类，封装特定领域的能力（YAML 定义） |
| **Memory** | `BaseMemory` | 记忆基类，管理对话历史 |
| **Hook** | `MiddlewareHook` | 生命周期钩子，支持 Agent 运行前后的回调 |

### 模块详解

#### 1. `agent/` — Agent 核心模块

- **`BaseAgent`** (`base.py`): 抽象基类，定义 `run()` 和 `stream()` 异步接口
- **`ReActAgent`** (`react.py`): 基于 **ReAct**（Reasoning + Acting）模式的核心 Agent 实现，循环执行"思考→调用工具→观察结果"直到得出最终答案
- **`SubAgent`** (`subagent.py`): 子 Agent 定义，支持 `user`/`project`/`custom` 三种作用域
- **`SubAgentLoader`** (`loader.py`): 从 YAML 配置文件加载子 Agent 定义
- **`AgentRegistry`** (`registry.py`): 管理 Agent 的注册、发现和按作用域加载
- **`TaskTool`** (`task.py`): 将复杂任务拆分为多个子任务并委托给子 Agent 执行

#### 2. `hooks/` — 钩子/中间件系统

类似 Web 框架的中间件管道，在 Agent 生命周期的各个阶段插入自定义逻辑：

- **事件节点**: `on_user_message`, `on_llm_call`, `on_llm_chunk`, `on_tool_call`, `on_agent_end`
- **内置中间件**:
  - `compaction.py` — Token 超限时自动压缩上下文
  - `interrupt.py` — 中断处理
  - `logging.py` — 运行日志
  - `metrics.py` — 用量与耗时指标
  - `retry.py` — LLM 调用失败自动重试
  - `tracing.py` — 调用链追踪

#### 3. `llm/` — LLM 抽象层

- **`BaseLLM`** (`base.py`): 定义 `chat()` 和 `chat_stream()` 接口
- **`OpenAILLM`** (`openai.py`): OpenAI API 的具体实现（支持 GPT-4o 等模型）
- **`types.py`**: 核心数据模型 — `Message`, `ToolCall`, `ToolDefinition`, `Usage`, `LLMResponse`

#### 4. `memory/` — 对话记忆模块

- **`BaseMemory`** (`base.py`): 定义 `add()`, `get()`, `clear()` 接口
- **`ConversationMemory`** (`conversation.py`): 基于内存的列表存储，简单地将消息追加到列表

#### 5. `skill/` — 技能模块

技能是可复用的指令集合，通过 YAML 文件定义，支持按作用域组织：

- **`Skill`/`SkillLoader`** (`base.py`): 技能定义（name, description, instructions）+ 从 YAML 加载
- **`SkillRegistry`** (`registry.py`): 按作用域路径扫描并注册技能
- **`SkillTool`** (`tool.py`): **渐进式披露** — 将技能包装为工具，LLM 先看到技能名，调用时才加载完整指令，避免上下文被无关信息填满

#### 6. `tool/` — 工具模块

- **`BaseTool`** (`base.py`): 抽象基类，定义 `name`, `description`, `parameters`（JSON Schema）, `execute()`
- **`ToolRegistry`** (`registry.py`): 按名称管理工具的注册与查找
- **内置工具集** (`builtin/`):
  - `BashTool` — 安全执行 bash 命令（限制危险命令）
  - `CalculatorTool` — 数学表达式求值
  - `ReadFileTool` — 读取文件内容
  - `WriteFileTool` — 写入文件
  - `EditFileTool` — 基于 diff/patch 的文件编辑
  - `TodoWriteTool` — 写入待办事项
  - `FileToolMixin` — 文件操作混入基类

### Execution Flow

```
User Input
    │
    ▼
┌───────────────────────────────────────────┐
│  Agent.run()                              │
│                                           │
│  ┌──────────┐   ┌──────────┐   ┌───────┐  │
│  │  Thought  │──▶│  Action  │──▶│Observ.│  │
│  │  (LLM)   │   │ (Tool)   │   │(Result)│  │
│  └──────────┘   └──────────┘   └───────┘  │
│       │              │              │      │
│       └─────── ReAct Loop ──────────┘      │
│                                           │
│  ← ← ← ← ← ← until Final Answer → → → →  │
└───────────────────────────────────────────┘
    │
    ▼
Final Answer
```

整套流程通过 **Hook 管道** 贯穿，每个阶段都可以插入中间件执行横切关注点（日志、指标、重试、压缩等）。

## Creating Custom Tools

```python
from zero_agent import BaseTool

class WeatherTool(BaseTool):
    name = "weather"
    description = "Get weather for a city"
    parameters = {
        "type": "object",
        "properties": {
            "city": {"type": "string"}
        },
        "required": ["city"]
    }
    
    async def execute(self, *, city: str) -> str:
        return f"Weather in {city}: 25°C, sunny"
```

## Running Tests

```bash
uv run pytest -v
```

## License

MIT
