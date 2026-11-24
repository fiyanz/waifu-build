"""Riwayat percakapan per channel. Inti immutable (fungsi murni) + pembungkus mutable tipis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class Message:
    """Pesan immutable."""

    author: str
    content: str
    is_bot: bool = False


@dataclass(frozen=True)
class HistoryState:
    """State riwayat immutable."""

    history: Dict[int, Tuple[Message, ...]] = field(default_factory=dict)
    max_messages: int = 20
    max_context: int = 10


def create_history(max_messages: int = 20, max_context: int = 10) -> HistoryState:
    return HistoryState(history={}, max_messages=max_messages, max_context=max_context)


def get_history(state: HistoryState, channel_id: int) -> Tuple[Message, ...]:
    return state.history.get(channel_id, ())


def add_message(
    state: HistoryState, channel_id: int, author: str, content: str, is_bot: bool = False
) -> HistoryState:
    """Tambah pesan dan kembalikan state baru (dipangkas ke `max_messages`)."""
    updated = get_history(state, channel_id) + (Message(author, content, is_bot),)
    if len(updated) > state.max_messages:
        updated = updated[-state.max_messages :]
    return HistoryState(
        history={**state.history, channel_id: updated},
        max_messages=state.max_messages,
        max_context=state.max_context,
    )


def to_chat_messages(state: HistoryState, channel_id: int) -> list[dict]:
    """Ubah riwayat jadi pesan role-tagged format OpenAI/OpenRouter.

    Pesan user diberi awalan nama supaya model bisa membedakan banyak pembicara.
    """
    recent = get_history(state, channel_id)[-state.max_context :]
    return [
        {"role": "assistant", "content": m.content}
        if m.is_bot
        else {"role": "user", "content": f"{m.author}: {m.content}"}
        for m in recent
    ]


def clear_history(state: HistoryState, channel_id: int) -> HistoryState:
    if channel_id not in state.history:
        return state
    return HistoryState(
        history={k: v for k, v in state.history.items() if k != channel_id},
        max_messages=state.max_messages,
        max_context=state.max_context,
    )


class ConversationHistory:
    """Pembungkus mutable di atas fungsi murni di atas."""

    def __init__(self, max_messages: int = 20, max_context: int = 10):
        self._state = create_history(max_messages, max_context)

    def add_message(self, channel_id: int, author: str, content: str, is_bot: bool = False) -> None:
        self._state = add_message(self._state, channel_id, author, content, is_bot)

    def chat_messages(self, channel_id: int) -> list[dict]:
        return to_chat_messages(self._state, channel_id)

    def clear(self, channel_id: int) -> None:
        self._state = clear_history(self._state, channel_id)
