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
├── main.py                          # 主入口文件
├── pyproject.toml                   # 项目元数据和构建配置
├── CLAUDE.md                        # Claude 配置说明
├── src/
│   └── zero_agent/                  # 主包
│       ├── __init__.py
│       ├── config.py                # 配置管理（环境变量等）
│       │
│       ├── agent/                   # 智能体模块
│       │   ├── base.py              # BaseAgent 抽象基类
│       │   ├── loader.py            # Agent 加载器
│       │   ├── react.py             # ReAct 模式 Agent 实现
│       │   ├── registry.py          # Agent 注册表
│       │   ├── subagent.py          # 子 Agent 实现
│       │   └── task.py              # 任务定义
│       │
│       ├── context/                 # 上下文管理模块
│       │   ├── __init__.py
│       │   └── compactor.py         # 上下文压缩器
│       │
│       ├── hooks/                   # 钩子模块（生命周期回调）
│       │   ├── __init__.py
│       │   ├── registry.py          # Hook 注册表
│       │   └── types.py             # Hook 类型定义
│       │
│       ├── llm/                     # 大语言模型模块
│       │   ├── __init__.py
│       │   ├── base.py              # BaseLLM 抽象基类
│       │   ├── openai.py            # OpenAI API 实现
│       │   └── types.py             # 消息、工具调用等类型定义
│       │
│       ├── memory/                  # 记忆模块
│       │   ├── __init__.py
│       │   ├── base.py              # BaseMemory 抽象基类
│       │   └── conversation.py      # 对话记忆实现（内存存储）
│       │
│       ├── skill/                   # 技能模块
│       │   ├── __init__.py
│       │   ├── base.py              # BaseSkill 抽象基类
│       │   ├── registry.py          # 技能注册表
│       │   └── tool.py              # 技能工具封装
│       │
│       └── tool/                    # 工具模块
│           ├── __init__.py
│           ├── base.py              # BaseTool 抽象基类
│           ├── registry.py          # 工具注册表
│           └── builtin/             # 内置工具集
│               ├── __init__.py
│               ├── bash_tool.py     # Bash 命令执行工具
│               ├── calculator.py    # 计算器工具
│               ├── edit_file.py     # 文件编辑工具
│               ├── read_file.py     # 文件读取工具
│               ├── todowrite.py     # 待办写入工具
│               └── write_file.py    # 文件写入工具
│
└── tests/                           # 测试目录
    ├── __init__.py
    ├── test_agent.py                # Agent 测试
    ├── test_agent_registry.py       # Agent 注册表测试
    ├── test_bash_tool.py            # Bash 工具测试
    ├── test_context_compactor.py    # 上下文压缩器测试
    ├── test_edit_file.py            # 文件编辑工具测试
    ├── test_hooks.py                # Hook 测试
    ├── test_memory.py               # 记忆模块测试
    ├── test_read_file.py            # 读取文件工具测试
    ├── test_skill.py                # 技能模块测试
    ├── test_task.py                 # 任务测试
    ├── test_todowrite.py            # 待办写入工具测试
    ├── test_tool.py                 # 工具模块测试
    └── test_write_file.py           # 写入文件工具测试
```

## Architecture

### Core Abstractions

| Layer | Base Class | Description |
|-------|-----------|-------------|
| **Agent** | `BaseAgent` | Agent 基类，定义了运行循环和工具调用逻辑 |
| **LLM** | `BaseLLM` | 大语言模型接口，支持 OpenAI 等 Provider |
| **Tool** | `BaseTool` | 工具基类，Agent 可调用的外部能力 |
| **Skill** | `BaseSkill` | 技能基类，封装特定领域的能力 |
| **Memory** | `BaseMemory` | 记忆基类，管理对话历史 |
| **Hook** | `HookType` | 生命周期钩子，支持 Agent 运行前后的回调 |
| **Context** | `Compactor` | 上下文压缩器，管理 Token 窗口 |

### Execution Flow

1. Agent 接收用户输入，调用 LLM 生成思考（Thought）
2. LLM 返回行动（Action），Agent 执行对应工具
3. 工具执行结果作为观察（Observation）反馈给 LLM
4. 循环直至得到最终答案或达到最大迭代次数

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
