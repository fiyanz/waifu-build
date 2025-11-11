from typing import List, Dict, Tuple
from dataclasses import dataclass
from functools import reduce

@dataclass(frozen=True)
class Message:
    """Immutable message representation."""
    author: str
    content: str
    is_bot: bool = False

@dataclass(frozen=True)
class HistoryState:
    """Immutable history state."""
    history: Dict[int, Tuple[Message, ...]] = None
    max_messages: int = 20
    max_context: int = 10
    
    def __post_init__(self):
        if self.history is None:
            object.__setattr__(self, 'history', {})

def create_history(max_messages: int = 20, max_context: int = 10) -> HistoryState:
    """Create initial history state."""
    return HistoryState(history={}, max_messages=max_messages, max_context=max_context)

def get_history(state: HistoryState, channel_id: int) -> Tuple[Message, ...]:
    """Pure function: Get history for a channel."""
    return state.history.get(channel_id, ())

def add_message(state: HistoryState, channel_id: int, author: str, content: str, is_bot: bool = False) -> HistoryState:
    """Pure function: Add message and return new state."""
    msg = Message(author=author, content=content, is_bot=is_bot)
    current = get_history(state, channel_id)
    updated = current + (msg,)
    
    if len(updated) > state.max_messages:
        updated = updated[-state.max_messages:]
    
    new_history = {**state.history, channel_id: updated}
    return HistoryState(history=new_history, max_messages=state.max_messages, max_context=state.max_context)

def format_context(state: HistoryState, channel_id: int) -> str:
    """Pure function: Format conversation context."""
    history = get_history(state, channel_id)[-state.max_context:]
    
    if not history:
        return ""
    
    def format_message(msg: Message) -> str:
        prefix = "Kurisu" if msg.is_bot else msg.author
        return f"{prefix}: {msg.content}"
    
    lines = ["=== RIWAYAT PERCAKAPAN ==="]
    lines.extend(map(format_message, history))
    lines.append("=== PESAN SAAT INI ===")
    
    return "\n".join(lines)

def clear_history(state: HistoryState, channel_id: int) -> HistoryState:
    """Pure function: Clear history for a channel."""
    if channel_id not in state.history:
        return state
    
    new_history = {k: v for k, v in state.history.items() if k != channel_id}
    return HistoryState(history=new_history, max_messages=state.max_messages, max_context=state.max_context)

# Backward compatibility wrapper
class ConversationHistory:
    """Wrapper class for backward compatibility."""
    def __init__(self, max_messages: int = 20, max_context: int = 10):
        self._state = create_history(max_messages, max_context)
    
    def get_history(self, channel_id: int) -> List[Dict]:
        messages = get_history(self._state, channel_id)
        return [{'author': m.author, 'content': m.content, 'is_bot': m.is_bot} for m in messages]
    
    def add_message(self, channel_id: int, author: str, content: str, is_bot: bool = False) -> None:
        self._state = add_message(self._state, channel_id, author, content, is_bot)
    
    def format_context(self, channel_id: int) -> str:
        return format_context(self._state, channel_id)
    
    def clear_history(self, channel_id: int):
        self._state = clear_history(self._state, channel_id)