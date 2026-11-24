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
