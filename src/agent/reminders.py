"""Penjadwal reminder: polling SQLite, tahan restart (reminder dimuat dari database)."""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Optional

from src.memory.store import MemoryStore, Reminder
from src.utils.logging_config import logger

MAX_DELIVERY_ATTEMPTS = 3

Deliver = Callable[[Reminder], Awaitable[None]]


class ReminderScheduler:
    def __init__(self, store: MemoryStore, deliver: Deliver, interval: float = 5.0):
        self._store = store
        self._deliver = deliver
        self._interval = interval
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def tick(self) -> int:
        """Kirim semua reminder yang jatuh tempo. Mengembalikan jumlah yang terkirim."""
        sent = 0
        for reminder in await self._store.due_reminders():
            try:
                await self._deliver(reminder)
            except Exception:
                attempts = await self._store.bump_reminder_attempts(reminder.id)
                logger.exception("Gagal mengirim reminder %s (percobaan %d)", reminder.id, attempts)
                if attempts >= MAX_DELIVERY_ATTEMPTS:
                    await self._store.mark_reminder_done(reminder.id)
                continue
            await self._store.mark_reminder_done(reminder.id)
            sent += 1
        return sent

    async def _run(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Penjadwal reminder error")
            await asyncio.sleep(self._interval)
