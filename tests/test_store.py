import time

import pytest

from src.memory.store import MAX_FACTS_PER_USER, MAX_PENDING_REMINDERS_PER_USER, MemoryStore


@pytest.fixture
async def store():
    s = await MemoryStore(":memory:").open()
    yield s
    await s.close()


async def test_messages_roundtrip_in_order(store):
    for i in range(5):
        await store.add_message(1, "A", f"m{i}", is_bot=i % 2 == 1)
    recent = await store.recent_messages(1, limit=3)
    assert [m.content for m in recent] == ["m2", "m3", "m4"]
    assert [m.is_bot for m in recent] == [False, True, False]


async def test_messages_isolated_by_channel(store):
    await store.add_message(1, "A", "satu", False)
    await store.add_message(2, "B", "dua", False)
    assert [m.content for m in await store.recent_messages(1, 10)] == ["satu"]


async def test_prune_messages(store):
    ids = [await store.add_message(1, "A", f"m{i}", False) for i in range(4)]
    await store.prune_messages(1, ids[1])
    assert [m.content for m in await store.recent_messages(1, 10)] == ["m2", "m3"]


async def test_facts_unique_and_per_user(store):
    assert await store.add_fact(1, "suka kopi") is not None
    assert await store.add_fact(1, "suka kopi") is None  # duplikat
    assert await store.add_fact(2, "suka kopi") is not None  # user lain boleh sama
    assert await store.add_fact(1, "   ") is None


async def test_fact_quota(store):
    for i in range(MAX_FACTS_PER_USER):
        assert await store.add_fact(1, f"fakta {i}") is not None
    assert await store.add_fact(1, "kelebihan") is None


async def test_search_facts_escapes_wildcards(store):
    await store.add_fact(1, "diskon 100% hari ini")
    await store.add_fact(1, "suka kucing")
    assert len(await store.search_facts(1, "%")) == 1
    assert len(await store.search_facts(1, "_")) == 0
    assert [f.fact for f in await store.search_facts(1, "kucing")] == ["suka kucing"]


async def test_delete_fact_only_own(store):
    fid = await store.add_fact(1, "rahasia")
    assert await store.delete_fact(2, fid) is False
    assert await store.delete_fact(1, fid) is True
    assert await store.list_facts(1) == []


async def test_summary_upsert(store):
    assert await store.get_summary(1) is None
    await store.set_summary(1, "pertama", 5)
    await store.set_summary(1, "kedua", 9)
    s = await store.get_summary(1)
    assert (s.text, s.up_to_id) == ("kedua", 9)


async def test_reminder_lifecycle(store):
    rid = await store.add_reminder(1, 10, "minum", time.time() - 1, guild_id=5, mode="voice")
    future = await store.add_reminder(1, 10, "nanti", time.time() + 3600)
    due = await store.due_reminders()
    assert [r.id for r in due] == [rid]
    assert (due[0].guild_id, due[0].mode) == (5, "voice")
    assert len(await store.list_reminders(1)) == 2

    await store.mark_reminder_done(rid)
    assert await store.due_reminders() == []
    assert [r.id for r in await store.list_reminders(1)] == [future]


async def test_cancel_reminder_only_own(store):
    rid = await store.add_reminder(1, 10, "x", time.time() + 60)
    assert await store.cancel_reminder(2, rid) is False
    assert await store.cancel_reminder(1, rid) is True
    assert await store.cancel_reminder(1, rid) is False


async def test_reminder_quota(store):
    for i in range(MAX_PENDING_REMINDERS_PER_USER):
        assert await store.add_reminder(1, 10, f"r{i}", time.time() + 60) is not None
    assert await store.add_reminder(1, 10, "kelebihan", time.time() + 60) is None
    assert await store.add_reminder(2, 10, "user lain ok", time.time() + 60) is not None


async def test_persists_across_reopen(tmp_path):
    path = tmp_path / "sub" / "db.sqlite"
    s1 = await MemoryStore(path).open()
    await s1.add_fact(1, "ingat aku")
    await s1.close()
    s2 = await MemoryStore(path).open()
    assert [f.fact for f in await s2.list_facts(1)] == ["ingat aku"]
    await s2.close()


async def test_use_before_open_raises():
    with pytest.raises(RuntimeError):
        await MemoryStore().add_fact(1, "x")
