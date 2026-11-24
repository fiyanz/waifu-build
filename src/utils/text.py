"""Fungsi teks murni: pencocokan kata kunci dan pemecahan pesan."""

from __future__ import annotations

import re
from typing import Iterable

DISCORD_MESSAGE_LIMIT = 2000


def contains_keyword(content: str, keywords: Iterable[str]) -> bool:
    """True bila salah satu kata kunci muncul sebagai kata utuh (bukan potongan kata)."""
    for keyword in keywords:
        keyword = keyword.strip()
        if not keyword:
            continue
        pattern = rf"(?<!\w){re.escape(keyword)}(?!\w)"
        if re.search(pattern, content, flags=re.IGNORECASE):
            return True
    return False


def split_message(text: str, limit: int = DISCORD_MESSAGE_LIMIT) -> list[str]:
    """Pecah teks menjadi potongan <= `limit`, diutamakan di batas paragraf/baris/kata."""
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    while len(text) > limit:
        window = text[:limit]
        cut = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
        if cut <= 0:
            cut = limit  # tidak ada pemisah: potong paksa
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        chunks.append(text)
    return chunks


_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")


def split_sentences(text: str) -> list[str]:
    """Pecah teks menjadi kalimat (dipakai untuk streaming TTS)."""
    parts = _SENTENCE_END.split(text.strip())
    return [part.strip() for part in parts if part and part.strip()]


_BOUNDARY = re.compile(r"(?<=[.!?…])[\"')\]]*(?:\s+|$)|\n+")


class SentenceChunker:
    """Pecah aliran token LLM menjadi kalimat utuh secepat mungkin (untuk TTS per kalimat).

    Fragmen yang lebih pendek dari `min_chars` digabung dengan kalimat berikutnya supaya
    "Hm." atau "Oke." tidak dikirim sebagai klip suara tersendiri.
    """

    def __init__(self, min_chars: int = 12):
        self._min_chars = min_chars
        self._buffer = ""

    def feed(self, delta: str) -> list[str]:
        self._buffer += delta
        out: list[str] = []
        start = 0
        for match in _BOUNDARY.finditer(self._buffer):
            end = match.end()
            candidate = self._buffer[start:end].strip()
            # Titik di akhir buffer mungkin belum final ("3." menunggu ".5"): tunggu karakter berikutnya.
            if match.end() == len(self._buffer) and not self._buffer.endswith(("\n", " ")):
                break
            if len(candidate) >= self._min_chars:
                out.append(candidate)
                start = end
        self._buffer = self._buffer[start:]
        return out

    def flush(self) -> list[str]:
        rest = self._buffer.strip()
        self._buffer = ""
        return [rest] if rest else []


_JOIN_STRONG = r"(?:join|joins|joining|gabung|ngegabung|nimbrung)"  # cukup jelas bila pesannya pendek
_JOIN_WEAK = r"(?:masuk|ikut|ikutan)"  # hanya bila ada kata voice/vc
_VOICE_CONTEXT = r"(?:voice|vc|suara|channel|sini|here)"
_QUESTION_START = re.compile(r"^(?:kenapa|mengapa|why|kapan|when|how|gimana|bagaimana)\b", re.IGNORECASE)


def is_join_request(text: str) -> bool:
    """True bila pesan meminta bot bergabung ke voice channel ("kurisu join vc", "masuk ke voice dong").

    Sengaja konservatif: hanya dipanggil untuk pesan yang sudah ditujukan ke bot. Pesan panjang tanpa
    kata voice/vc (mis. "aku join server baru kemarin") tidak dihitung.
    """
    cleaned = re.sub(r"@\S+", " ", text)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned).strip().lower()
    if not cleaned or _QUESTION_START.match(cleaned):
        return False
    words = cleaned.split()
    has_context = re.search(rf"(?<!\w){_VOICE_CONTEXT}(?!\w)", cleaned) is not None
    if re.search(rf"(?<!\w){_JOIN_STRONG}(?!\w)", cleaned):
        # "join me/us" juga permintaan; selain itu butuh konteks voice atau pesan yang pendek.
        return has_context or len(words) <= 4 or re.search(r"(?<!\w)join\s+(?:me|us)(?!\w)", cleaned) is not None
    if re.search(rf"(?<!\w){_JOIN_WEAK}(?!\w)", cleaned):
        return has_context
    return False
