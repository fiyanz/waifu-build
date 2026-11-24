"""Tipe bersama untuk lapisan LLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Optional, Protocol, Sequence


class LLMError(Exception):
    """Kegagalan panggilan LLM. Pesannya aman dicatat, tapi JANGAN dikirim ke Discord."""


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # string JSON mentah dari model


@dataclass(frozen=True)
class Citation:
    url: str
    title: str = ""


@dataclass(frozen=True)
class LLMResult:
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    citations: tuple[Citation, ...] = ()
    finish_reason: str = ""  # mis. "stop", "length" (kehabisan token), "tool_calls"


@dataclass(frozen=True)
class StreamChunk:
    """Potongan streaming. Potongan terakhir membawa `result` lengkap."""

    text: str = ""
    result: Optional[LLMResult] = None


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: Optional[str] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> LLMResult: ...

    def stream(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: Optional[str] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> AsyncIterator[StreamChunk]: ...
