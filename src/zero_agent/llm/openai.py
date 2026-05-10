from __future__ import annotations

from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from zero_agent.config import settings
from zero_agent.llm.base import BaseLLM
from zero_agent.llm.types import (
    LLMResponse,
    Message,
    ToolCall,
    ToolDefinition,
    Usage,
)


class OpenAILLM(BaseLLM):
    """OpenAI LLM provider using the official async SDK."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.model = model if model is not None else settings.openai_model
        _api_key = api_key if api_key is not None else settings.openai_api_key
        _base_url = base_url if base_url is not None else settings.openai_base_url

        if client is not None:
            self._client = client
        elif _api_key is not None or _base_url is not None:
            self._client = AsyncOpenAI(api_key=_api_key, base_url=_base_url)
        else:
            self._client = AsyncOpenAI()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_openai_messages(messages: list[Message]) -> list[dict]:
        """Convert our Message objects to the OpenAI message format."""
        result: list[dict] = []
        for msg in messages:
            d: dict = {"role": msg.role, "content": msg.content}
            if msg.tool_calls is not None:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                d["tool_call_id"] = msg.tool_call_id
            if msg.reasoning_content is not None:
                d["reasoning_content"] = msg.reasoning_content
            result.append(d)
        return result

    @staticmethod
    def _to_openai_tools(
        tools: list[ToolDefinition] | None,
    ) -> list[dict] | None:
        if tools is None:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    @staticmethod
    def _parse_response(resp) -> LLMResponse:
        choice = resp.choices[0]
        content = choice.message.content
        tool_calls: list[ToolCall] | None = None
        if choice.message.tool_calls:
            tool_calls = [
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                )
                for tc in choice.message.tool_calls
            ]
        usage = None
        if resp.usage:
            usage = Usage(
                prompt_tokens=resp.usage.prompt_tokens,
                completion_tokens=resp.usage.completion_tokens,
                total_tokens=resp.usage.total_tokens,
            )
        reasoning_content = getattr(choice.message, "reasoning_content", None) or None
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
            reasoning_content=reasoning_content,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
        }
        openai_tools = self._to_openai_tools(tools)
        if openai_tools is not None:
            kwargs["tools"] = openai_tools

        resp = await self._client.chat.completions.create(**kwargs)
        return self._parse_response(resp)

    async def chat_stream(
        self,
        messages: list[Message],
        *,
        tools: list[ToolDefinition] | None = None,
    ) -> AsyncIterator[LLMResponse]:
        kwargs: dict = {
            "model": self.model,
            "messages": self._to_openai_messages(messages),
            "stream": True,
        }
        openai_tools = self._to_openai_tools(tools)
        if openai_tools is not None:
            kwargs["tools"] = openai_tools

        accumulated_tool_calls: dict[int, dict] = {}

        stream = await self._client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta

            content = delta.content if delta.content else None

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    if idx not in accumulated_tool_calls:
                        accumulated_tool_calls[idx] = {"id": "", "name": "", "arguments": ""}
                    acc = accumulated_tool_calls[idx]
                    if tc_delta.id:
                        acc["id"] = tc_delta.id
                    if tc_delta.function:
                        if tc_delta.function.name:
                            acc["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            acc["arguments"] += tc_delta.function.arguments

            finish_reason = choice.finish_reason or ""

            final_tool_calls: list[ToolCall] | None = None
            if finish_reason and accumulated_tool_calls:
                final_tool_calls = [
                    ToolCall(
                        id=acc["id"],
                        name=acc["name"],
                        arguments=acc["arguments"],
                    )
                    for acc in accumulated_tool_calls.values()
                ]

            usage = None
            if chunk.usage:
                usage = Usage(
                    prompt_tokens=chunk.usage.prompt_tokens,
                    completion_tokens=chunk.usage.completion_tokens,
                    total_tokens=chunk.usage.total_tokens,
                )

            reasoning_content = getattr(delta, "reasoning_content", None) or None

            yield LLMResponse(
                content=content,
                tool_calls=final_tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                reasoning_content=reasoning_content,
            )

    async def get_context_window(self) -> int:
        return settings.context_window_tokens