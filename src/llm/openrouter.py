"""Klien OpenRouter lewat SDK `openai` (API-nya kompatibel dengan OpenAI)."""

from __future__ import annotations

from typing import Any, AsyncIterator, Optional, Sequence

import openai
from openai import AsyncOpenAI

from src.config import DEFAULT_BASE_URL
from src.llm.types import Citation, LLMError, LLMResult, StreamChunk, ToolCall
from src.utils.logging_config import logger


class OpenRouterProvider:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        temperature: float = 0.7,
        max_tokens: int = 500,
        reasoning_effort: str = "",
        client: Optional[AsyncOpenAI] = None,
    ):
        self._reasoning_effort = reasoning_effort
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={"X-Title": "waifu-build"},
            timeout=60.0,
            max_retries=2,
        )

    def _request_kwargs(
        self,
        messages: Sequence[dict[str, Any]],
        model: Optional[str],
        tools: Optional[Sequence[dict[str, Any]]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        extra_body: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model or self._model,
            "messages": list(messages),
            "temperature": self._temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }
        if tools:
            kwargs["tools"] = list(tools)
        body = dict(extra_body or {})
        if self._reasoning_effort:
            body.setdefault("reasoning", {"effort": self._reasoning_effort})
        if body:
            kwargs["extra_body"] = body
        return kwargs

    @staticmethod
    def _parse_citations(message: Any) -> tuple[Citation, ...]:
        """Sitasi web (`annotations`) bukan field bertipe di SDK, jadi dibaca dari data mentah."""
        extra = getattr(message, "model_extra", None) or {}
        citations: list[Citation] = []
        for ann in extra.get("annotations") or []:
            if isinstance(ann, dict) and ann.get("type") == "url_citation":
                info = ann.get("url_citation") or {}
                if info.get("url"):
                    citations.append(Citation(url=info["url"], title=info.get("title") or ""))
        return tuple(citations)

    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: Optional[str] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> LLMResult:
        kwargs = self._request_kwargs(messages, model, tools, temperature, max_tokens, extra_body)
        try:
            response = await self._client.chat.completions.create(**kwargs)
        except openai.OpenAIError as exc:
            logger.error("Panggilan OpenRouter gagal (%s): %s", kwargs["model"], exc)
            raise LLMError(f"OpenRouter gagal: {type(exc).__name__}") from exc

        if not response.choices:
            raise LLMError("OpenRouter tidak mengembalikan pilihan jawaban")
        message = response.choices[0].message
        finish_reason = getattr(response.choices[0], "finish_reason", None) or ""
        calls = tuple(
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
            for tc in (message.tool_calls or [])
            if getattr(tc, "function", None)
        )
        return LLMResult(
            content=message.content or "",
            tool_calls=calls,
            citations=self._parse_citations(message),
            finish_reason=finish_reason,
        )

    async def stream(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: Optional[str] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[StreamChunk]:
        kwargs = self._request_kwargs(messages, model, tools, temperature, max_tokens, extra_body)
        text_parts: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        finish_reason = ""

        try:
            response = await self._client.chat.completions.create(stream=True, **kwargs)
            async for chunk in response:
                if not chunk.choices:
                    continue
                finish_reason = getattr(chunk.choices[0], "finish_reason", None) or finish_reason
                delta = chunk.choices[0].delta
                if delta.content:
                    text_parts.append(delta.content)
                    yield StreamChunk(text=delta.content)
                for tc in delta.tool_calls or []:
                    slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["name"] = tc.function.name
                        if tc.function.arguments:
                            slot["arguments"] += tc.function.arguments
        except openai.OpenAIError as exc:
            logger.error("Streaming OpenRouter gagal (%s): %s", kwargs["model"], exc)
            raise LLMError(f"OpenRouter gagal: {type(exc).__name__}") from exc

        tool_calls = tuple(
            ToolCall(id=s["id"], name=s["name"], arguments=s["arguments"] or "{}")
            for _, s in sorted(calls.items())
            if s["name"]
        )
        yield StreamChunk(
            result=LLMResult(content="".join(text_parts), tool_calls=tool_calls, finish_reason=finish_reason)
        )
