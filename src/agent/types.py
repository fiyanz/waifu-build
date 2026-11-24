"""Tipe bersama agent. Dipisah agar loop dan tools tidak saling impor melingkar."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from src.agent.persona import Mode
from src.llm.types import LLMProvider
from src.memory.store import MemoryStore


@dataclass(frozen=True)
class Turn:
    """Satu giliran masukan dari pengguna."""

    channel_id: int
    author_id: int
    author_name: str
    text: str
    mode: Mode = "text"
    is_trusted: bool = False
    guild_id: Optional[int] = None


@dataclass
class ToolContext:
    """Apa yang boleh dipakai sebuah tool saat dieksekusi."""

    turn: Turn
    store: MemoryStore
    provider: LLMProvider
    services: dict[str, Any] = field(default_factory=dict)
