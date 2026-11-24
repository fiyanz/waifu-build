"""Fixture dan fake bersama untuk semua tes."""

from __future__ import annotations

from typing import Any, AsyncIterator, Optional, Sequence

import pytest

from src.agent.persona import Persona
from src.llm.types import LLMError, LLMResult, StreamChunk, ToolCall


class FakeProvider:
    """LLMProvider palsu: mengembalikan hasil berurutan dan mencatat semua panggilan."""

    def __init__(self, results: Optional[Sequence[LLMResult | Exception | str]] = None):
        self._results = list(results or [LLMResult(content="halo")])
        self.calls: list[dict[str, Any]] = []

    def _next(self) -> LLMResult:
        item = self._results.pop(0) if len(self._results) > 1 else self._results[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            return LLMResult(content=item)
        return item

    async def complete(
        self, messages, *, model=None, tools=None, temperature=None, max_tokens=None, extra_body=None
    ):
        self.calls.append(
            {"messages": list(messages), "tools": tools, "model": model, "extra_body": extra_body}
        )
        return self._next()

    async def stream(
        self, messages, *, model=None, tools=None, temperature=None, max_tokens=None, extra_body=None
    ) -> AsyncIterator[StreamChunk]:
        self.calls.append(
            {"messages": list(messages), "tools": tools, "model": model, "extra_body": extra_body}
        )
        result = self._next()
        for word in result.content.split(" "):
            yield StreamChunk(text=word + " ")
        yield StreamChunk(result=result)


@pytest.fixture
def persona() -> Persona:
    return Persona(
        key="test",
        name="Kurisu",
        prompt="Kamu adalah Kurisu.",
        metadata={"error_reply": "error in character"},
    )


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


__all__ = ["FakeProvider", "LLMError", "LLMResult", "ToolCall"]
