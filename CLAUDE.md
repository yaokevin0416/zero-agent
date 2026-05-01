# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Test Commands

```bash
# Install dependencies
uv sync

# Run all tests
uv run pytest -v

# Run a single test file
uv run pytest tests/test_tool.py -v

# Run a specific test
uv run pytest tests/test_tool.py::TestCalculatorTool::test_simple_addition -v

# Run the example
uv run python main.py
```

## Architecture Overview

**zero-agent** is an async-first AI Agent framework built around the ReAct (Reasoning + Acting) pattern.

### Core Abstractions

The framework is organized around four abstract base classes that define extension points:

1. **BaseAgent** (`src/zero_agent/agent/base.py`): Defines `run(prompt: str) -> str` and `stream(prompt: str) -> AsyncIterator[str]`. The main entry point for agent implementations.

2. **BaseLLM** (`src/zero_agent/llm/base.py`): Defines `chat(messages, tools) -> LLMResponse` and `chat_stream()`. Implementations handle provider-specific API details. Currently only `OpenAILLM` exists.

3. **BaseTool** (`src/zero_agent/tool/base.py`): Tools are classes with `name`, `description`, `parameters` (JSON Schema), and an async `execute(**kwargs) -> str` method. The `ToolRegistry` manages tool registration and lookup by name.

4. **BaseMemory** (`src/zero_agent/memory/base.py`): Stores conversation history. `ConversationMemory` provides a simple in-memory implementation.

### ReAct Loop Implementation

`ReActAgent` (`src/zero_agent/agent/react.py`) implements the core loop:
1. Send messages + available tools to LLM
2. If LLM returns `tool_calls`, execute each tool and append results
3. Repeat until LLM returns content without tool calls (final answer)
4. Persist the full conversation to memory

The loop respects `max_iterations` (default from `MAX_ITERATIONS` env var) to prevent infinite loops.

### Configuration System

`config.py` provides a `Settings` dataclass that lazily reads from environment variables:
- `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` — LLM configuration
- `MAX_ITERATIONS` — Agent loop limit

`main.py` loads `.env` via `python-dotenv` before importing the framework.

### Data Flow

```
User Input
    ↓
ReActAgent.run() → builds messages from memory + input
    ↓
BaseLLM.chat(messages, tool_definitions) → LLMResponse
    ↓
[if tool_calls] → ToolRegistry.execute() → append results → loop
    ↓
[if final answer] → persist to memory → return result
```

### Adding a New LLM Provider

1. Create `src/zero_agent/llm/<provider>.py`
2. Subclass `BaseLLM`
3. Implement `chat()` to convert internal `Message`/`ToolDefinition` types to provider format, and parse responses into `LLMResponse`
4. Update `src/zero_agent/llm/__init__.py` to export

### Adding a New Tool

1. Subclass `BaseTool` in `src/zero_agent/tool/builtin/` or your own module
2. Define `name`, `description`, `parameters` (JSON Schema)
3. Implement async `execute(self, *, **kwargs) -> str`
4. Register with `ToolRegistry.register()`

### Key Implementation Notes

- All public APIs are async (`async def` / `AsyncIterator`). The framework uses `asyncio` throughout.
- `Message` dataclass uses `role: Literal["system", "user", "assistant", "tool"]` with optional `tool_calls` and `tool_call_id` fields.
- `CalculatorTool` uses AST-based safe evaluation (not `eval()`) to prevent code injection.
- The project uses `src/` layout with hatchling build backend.
