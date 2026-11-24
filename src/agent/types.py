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

    @property
    def context_id(self) -> int:
        """Kunci percakapan: satu per server, jadi teks di channel mana pun dan voice berbagi konteks.
        Di luar server (DM) dipakai ID channel. ID Discord (snowflake) unik lintas jenis, jadi tidak bentrok.
        `channel_id` tetap dipakai untuk TUJUAN aksi (reminder, kirim pesan)."""
        return self.guild_id if self.guild_id is not None else self.channel_id


@dataclass
class ToolContext:
    """Apa yang boleh dipakai sebuah tool saat dieksekusi."""

    turn: Turn
    store: MemoryStore
    provider: LLMProvider
    services: dict[str, Any] = field(default_factory=dict)
