"""Penyimpanan persisten (SQLite): riwayat pesan, fakta user, ringkasan channel, reminder."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import aiosqlite

MAX_FACTS_PER_USER = 100
MAX_PENDING_REMINDERS_PER_USER = 25

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id INTEGER NOT NULL,
    author     TEXT    NOT NULL,
    content    TEXT    NOT NULL,
    is_bot     INTEGER NOT NULL DEFAULT 0,
    created_at REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_channel ON messages(channel_id, id);

CREATE TABLE IF NOT EXISTS facts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL,
    fact       TEXT    NOT NULL,
    created_at REAL    NOT NULL,
    UNIQUE(user_id, fact)
);
CREATE INDEX IF NOT EXISTS idx_facts_user ON facts(user_id, id);

CREATE TABLE IF NOT EXISTS summaries (
    channel_id INTEGER PRIMARY KEY,
    summary    TEXT    NOT NULL,
    up_to_id   INTEGER NOT NULL,
    updated_at REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    guild_id   INTEGER,
    mode       TEXT    NOT NULL DEFAULT 'text',
    text       TEXT    NOT NULL,
    due_at     REAL    NOT NULL,
    created_at REAL    NOT NULL,
    attempts   INTEGER NOT NULL DEFAULT 0,
    done       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(done, due_at);
"""


@dataclass(frozen=True)
class StoredMessage:
    id: int
    author: str
    content: str
    is_bot: bool


@dataclass(frozen=True)
class Fact:
    id: int
    fact: str


@dataclass(frozen=True)
class Summary:
    text: str
    up_to_id: int


@dataclass(frozen=True)
class Reminder:
    id: int
    user_id: int
    channel_id: int
    guild_id: Optional[int]
    mode: str
    text: str
    due_at: float
    attempts: int = 0


class MemoryStore:
    def __init__(self, path: Path | str = ":memory:"):
        self._path = str(path)
        self._db: Optional[aiosqlite.Connection] = None

    async def open(self) -> "MemoryStore":
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.executescript(SCHEMA)
        await self._db.commit()
        return self

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("MemoryStore belum dibuka (panggil open())")
        return self._db

    # ---- pesan ----------------------------------------------------------------
    async def add_message(self, channel_id: int, author: str, content: str, is_bot: bool) -> int:
        cur = await self.db.execute(
            "INSERT INTO messages(channel_id, author, content, is_bot, created_at) VALUES (?,?,?,?,?)",
            (channel_id, author, content, int(is_bot), time.time()),
        )
        await self.db.commit()
        return cur.lastrowid

    async def recent_messages(self, channel_id: int, limit: int) -> list[StoredMessage]:
        cur = await self.db.execute(
            "SELECT id, author, content, is_bot FROM messages WHERE channel_id=? ORDER BY id DESC LIMIT ?",
            (channel_id, limit),
        )
        rows = await cur.fetchall()
        return [StoredMessage(r["id"], r["author"], r["content"], bool(r["is_bot"])) for r in reversed(rows)]

    async def messages_after(self, channel_id: int, after_id: int) -> list[StoredMessage]:
        cur = await self.db.execute(
            "SELECT id, author, content, is_bot FROM messages WHERE channel_id=? AND id>? ORDER BY id",
            (channel_id, after_id),
        )
        return [StoredMessage(r["id"], r["author"], r["content"], bool(r["is_bot"])) for r in await cur.fetchall()]

    async def prune_messages(self, channel_id: int, up_to_id: int) -> None:
        await self.db.execute("DELETE FROM messages WHERE channel_id=? AND id<=?", (channel_id, up_to_id))
        await self.db.commit()

    # ---- fakta ----------------------------------------------------------------
    async def add_fact(self, user_id: int, fact: str) -> Optional[int]:
        """Simpan fakta. Mengembalikan id, atau None bila duplikat / kuota penuh."""
        fact = fact.strip()
        if not fact:
            return None
        cur = await self.db.execute("SELECT COUNT(*) AS n FROM facts WHERE user_id=?", (user_id,))
        if (await cur.fetchone())["n"] >= MAX_FACTS_PER_USER:
            return None
        try:
            cur = await self.db.execute(
                "INSERT INTO facts(user_id, fact, created_at) VALUES (?,?,?)", (user_id, fact, time.time())
            )
        except aiosqlite.IntegrityError:
            return None
        await self.db.commit()
        return cur.lastrowid

    async def list_facts(self, user_id: int, limit: int = 20) -> list[Fact]:
        cur = await self.db.execute(
            "SELECT id, fact FROM facts WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit)
        )
        return [Fact(r["id"], r["fact"]) for r in await cur.fetchall()]

    async def search_facts(self, user_id: int, query: str, limit: int = 10) -> list[Fact]:
        escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        cur = await self.db.execute(
            "SELECT id, fact FROM facts WHERE user_id=? AND fact LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ?",
            (user_id, f"%{escaped}%", limit),
        )
        return [Fact(r["id"], r["fact"]) for r in await cur.fetchall()]

    async def delete_fact(self, user_id: int, fact_id: int) -> bool:
        """Hapus fakta MILIK user itu saja."""
        cur = await self.db.execute("DELETE FROM facts WHERE id=? AND user_id=?", (fact_id, user_id))
        await self.db.commit()
        return cur.rowcount > 0

    # ---- ringkasan ------------------------------------------------------------
    async def get_summary(self, channel_id: int) -> Optional[Summary]:
        cur = await self.db.execute("SELECT summary, up_to_id FROM summaries WHERE channel_id=?", (channel_id,))
        row = await cur.fetchone()
        return Summary(row["summary"], row["up_to_id"]) if row else None

    async def set_summary(self, channel_id: int, text: str, up_to_id: int) -> None:
        await self.db.execute(
            "INSERT INTO summaries(channel_id, summary, up_to_id, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(channel_id) DO UPDATE SET summary=excluded.summary, "
            "up_to_id=excluded.up_to_id, updated_at=excluded.updated_at",
            (channel_id, text, up_to_id, time.time()),
        )
        await self.db.commit()

    # ---- reminder -------------------------------------------------------------
    async def add_reminder(
        self,
        user_id: int,
        channel_id: int,
        text: str,
        due_at: float,
        *,
        guild_id: Optional[int] = None,
        mode: str = "text",
    ) -> Optional[int]:
        """Buat reminder. None bila user sudah punya terlalu banyak reminder tertunda."""
        cur = await self.db.execute(
            "SELECT COUNT(*) AS n FROM reminders WHERE user_id=? AND done=0", (user_id,)
        )
        if (await cur.fetchone())["n"] >= MAX_PENDING_REMINDERS_PER_USER:
            return None
        cur = await self.db.execute(
            "INSERT INTO reminders(user_id, channel_id, guild_id, mode, text, due_at, created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (user_id, channel_id, guild_id, mode, text, due_at, time.time()),
        )
        await self.db.commit()
        return cur.lastrowid

    @staticmethod
    def _reminder(row: aiosqlite.Row) -> Reminder:
        return Reminder(
            id=row["id"], user_id=row["user_id"], channel_id=row["channel_id"], guild_id=row["guild_id"],
            mode=row["mode"], text=row["text"], due_at=row["due_at"], attempts=row["attempts"],
        )

    async def due_reminders(self, now: Optional[float] = None) -> list[Reminder]:
        cur = await self.db.execute(
            "SELECT * FROM reminders WHERE done=0 AND due_at<=? ORDER BY due_at", (now or time.time(),)
        )
        return [self._reminder(r) for r in await cur.fetchall()]

    async def list_reminders(self, user_id: int) -> list[Reminder]:
        cur = await self.db.execute(
            "SELECT * FROM reminders WHERE user_id=? AND done=0 ORDER BY due_at", (user_id,)
        )
        return [self._reminder(r) for r in await cur.fetchall()]

    async def mark_reminder_done(self, reminder_id: int) -> None:
        await self.db.execute("UPDATE reminders SET done=1 WHERE id=?", (reminder_id,))
        await self.db.commit()

    async def bump_reminder_attempts(self, reminder_id: int) -> int:
        await self.db.execute("UPDATE reminders SET attempts=attempts+1 WHERE id=?", (reminder_id,))
        await self.db.commit()
        cur = await self.db.execute("SELECT attempts FROM reminders WHERE id=?", (reminder_id,))
        return (await cur.fetchone())["attempts"]

    async def cancel_reminder(self, user_id: int, reminder_id: int) -> bool:
        """Batalkan reminder MILIK user itu saja."""
        cur = await self.db.execute(
            "UPDATE reminders SET done=1 WHERE id=? AND user_id=? AND done=0", (reminder_id, user_id)
        )
        await self.db.commit()
        return cur.rowcount > 0
