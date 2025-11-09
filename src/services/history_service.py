from typing import List, Dict, Optional

class ConversationHistory:
    def __init__(self, max_messages:int=20, max_context: int=10):
        self.history: Dict[int, List[str]] = {}
        self.max_messages = max_messages
        self.max_context = max_context

    def get_history(self, channel_id: int) -> List[str]:
        return self.history.get(channel_id, [])

    def add_message(self, channel_id: int, author: str, content: str, is_bot: bool=False) -> None:
        if channel_id not in self.history:
            self.history[channel_id] = []
        
        self.history[channel_id].append({
            'author': author, 
            'content': content,
            'is_bot': is_bot
        })

        if len(self.history[channel_id]) > self.max_messages:
            self.history[channel_id] = self.history[channel_id][-self.max_messages:]

    def format_context(self, channel_id: int) -> str:
        history = self. get_history(channel_id)[ -self.max_context:]
        if not history:
            return ""

        lines = ["=== RIWAYAT PERCAKAPAN ==="]
        for msg in history:
            prefix = "Kurisu" if msg['is_bot'] else msg['author']
            lines.append(f"{prefix}: {msg['content']}")

        lines.append("=== PESAN SAAT INI ===")
        return "\n".join(lines)

    def clear_history(self, channel_id: int):
        if channel_id in self.history:
            del self.history[channel_id]