# zero-agent

An extensible AI Agent framework for Python with async-first design.

## Features

- **ReAct Pattern**: Thought → Action → Observation loop for tool-using agents
- **Async-First**: Built on `asyncio` for concurrent tool execution
- **Extensible**: Clean abstractions for agents, LLMs, tools, and memory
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

## Architecture

```
zero_agent/
├── agent/
│   ├── base.py          # BaseAgent ABC
│   └── react.py         # ReActAgent implementation
├── llm/
│   ├── base.py          # BaseLLM ABC
│   ├── openai.py        # OpenAI provider
│   └── types.py         # Message, ToolCall, etc.
├── tool/
│   ├── base.py          # BaseTool ABC
│   ├── registry.py      # ToolRegistry
│   └── builtin/         # Built-in tools
├── memory/
│   ├── base.py          # BaseMemory ABC
│   └── conversation.py  # In-memory storage
└── config.py            # Settings from env vars
```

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
