import asyncio
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient

from voicedm import app as app_module
from voicedm.app import create_app, prune_sessions
from voicedm.config import Config
from voicedm.storage import SILENCE, Storage, timestamp

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
NOW = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


def last_used(store: Storage, session_id: int, days_ago: float, now: datetime = NOW) -> None:
    moment = timestamp(now - timedelta(days=days_ago))
    with store._lock:  # the app may be using the connection meanwhile
        store._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (moment, session_id))


async def session_used(store: Storage, days_ago: float) -> int:
    session = await store.create_session("m", "v", "p")
    await store.add_message(session["id"], "user", "hello")
    last_used(store, session["id"], days_ago)
    return session["id"]


async def test_sessions_unused_for_too_long_go_with_their_messages(store):
    old = await session_used(store, 30)
    just_old = await session_used(store, 14.01)
    recent = await session_used(store, 13.99)
    today = await session_used(store, 0)
    assert await prune_sessions(store, 14, lambda: None, now=NOW) == 2
    assert [s["id"] for s in await store.list_sessions()] == [today, recent]
    for gone in (old, just_old):
        assert await store.get_session(gone) is None
        assert await store.messages(gone) == []
    assert [m["content"] for m in await store.messages(recent)] == ["hello"]
    assert await prune_sessions(store, 14, lambda: None, now=NOW) == 0  # nothing left


async def test_the_session_in_a_call_is_kept_however_old(store):
    in_call = await session_used(store, 60)
    other = await session_used(store, 60)
    assert await prune_sessions(store, 14, lambda: in_call, now=NOW) == 1
    assert await store.get_session(in_call) is not None
    assert await store.get_session(other) is None


async def test_age_is_counted_in_days(store):
    session = await session_used(store, 3)
    assert await prune_sessions(store, 7, lambda: None, now=NOW) == 0
    assert await prune_sessions(store, 2, lambda: None, now=NOW) == 1
    assert await store.get_session(session) is None


async def long_session(
    store: Storage, days_ago: float, spoken: int, silences: int = 0, now: datetime = NOW
) -> int:
    """A session used ``days_ago`` with ``spoken`` user and assistant messages and
    ``silences`` silence messages."""
    session = await store.create_session("m", "v", "p")
    for i in range(spoken):
        await store.add_message(session["id"], ("user", "assistant")[i % 2], f"line {i}")
    for _ in range(silences):
        await store.add_message(session["id"], "user", "(silence)", kind=SILENCE)
    last_used(store, session["id"], days_ago, now)
    return session["id"]


async def test_sessions_with_enough_messages_are_kept_however_old(store):
    # At least ``keep_messages`` keeps a session: 3 is enough, 2 is not.
    long = await long_session(store, 400, 3)
    longer = await long_session(store, 30, 4)
    short = await long_session(store, 30, 2)
    assert await prune_sessions(store, 14, lambda: None, now=NOW, keep_messages=3) == 1
    assert {s["id"] for s in await store.list_sessions()} == {long, longer}
    assert await store.get_session(short) is None
    assert len(await store.messages(long)) == 3


async def test_silences_do_not_make_a_session_long(store):
    padded = await long_session(store, 30, 2, silences=5)
    assert await prune_sessions(store, 14, lambda: None, now=NOW, keep_messages=3) == 1
    assert await store.get_session(padded) is None


async def test_keep_messages_zero_lets_long_sessions_go(store):
    long = await long_session(store, 30, 5)
    assert await prune_sessions(store, 14, lambda: None, now=NOW, keep_messages=0) == 1
    assert await store.get_session(long) is None


async def test_a_kept_long_session_can_still_be_deleted(store):
    long = await long_session(store, 400, 3)
    assert await prune_sessions(store, 14, lambda: None, now=NOW, keep_messages=3) == 0
    assert await store.delete_session(long)
    assert await store.get_session(long) is None
    assert await store.messages(long) == []


def old_database(tmp_path, days_ago: float) -> tuple[int, int]:
    """A database in ``tmp_path`` with one session used ``days_ago`` and one today."""
    store = Storage.in_dir(tmp_path)
    now = datetime.now(UTC)
    old = asyncio.run(store.create_session("m", "v", "p"))["id"]
    asyncio.run(store.add_message(old, "user", "hello"))
    last_used(store, old, days_ago, now)
    recent = asyncio.run(store.create_session("m", "v", "p"))["id"]
    store.close()
    return old, recent


def client_for(config: Config, bot: FakeBot | None = None) -> TestClient:
    app = create_app(config, transport=httpx.MockTransport(fake_upstreams), bot=bot or FakeBot())
    return TestClient(app)


def test_startup_deletes_unused_sessions(tmp_path):
    old, recent = old_database(tmp_path, 20)
    with client_for(replace(CONFIG, data_dir=tmp_path)) as client:
        assert [s["id"] for s in client.get("/api/sessions").json()] == [recent]
        assert client.get(f"/api/sessions/{old}").status_code == 404


def test_max_age_zero_keeps_every_session(tmp_path):
    old, recent = old_database(tmp_path, 400)
    with client_for(replace(CONFIG, data_dir=tmp_path, session_max_age_days=0)) as client:
        assert [s["id"] for s in client.get("/api/sessions").json()] == [recent, old]


def test_startup_keeps_long_sessions_and_lists_them_as_kept(tmp_path):
    store, now = Storage.in_dir(tmp_path), datetime.now(UTC)
    long = asyncio.run(long_session(store, 0, 2, now=now))
    short = asyncio.run(long_session(store, 0, 1, now=now))
    old_long = asyncio.run(long_session(store, 100, 2, now=now))
    old_short = asyncio.run(long_session(store, 100, 1, now=now))
    store.close()
    with client_for(replace(CONFIG, data_dir=tmp_path, session_keep_messages=2)) as client:
        listed = {s["id"]: s["kept"] for s in client.get("/api/sessions").json()}
        assert listed == {long: True, short: False, old_long: True}
        assert client.get(f"/api/sessions/{old_short}").status_code == 404


@pytest.mark.parametrize(
    "changes",
    [{"session_keep_messages": 0}, {"session_max_age_days": 0}],
    ids=["off", "no-pruning"],
)
def test_no_session_is_listed_as_kept_when_the_rule_does_not_apply(tmp_path, changes):
    store = Storage.in_dir(tmp_path)
    long = asyncio.run(long_session(store, 0, 3, now=datetime.now(UTC)))
    store.close()
    config = replace(CONFIG, data_dir=tmp_path, **{"session_keep_messages": 2, **changes})
    with client_for(config) as client:
        assert [(s["id"], s["kept"]) for s in client.get("/api/sessions").json()] == [(long, False)]


def test_pruning_goes_on_while_running_and_spares_the_call(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "PRUNE_INTERVAL", 0.05)
    with client_for(replace(CONFIG, data_dir=tmp_path)) as client:
        in_call = client.post("/api/sessions").json()["id"]
        other = client.post("/api/sessions").json()["id"]
        response = client.post("/api/offer", json={**make_offer(), "session_id": in_call})
        assert response.status_code == 200, response.text
        store = client.app.state.store
        for session_id in (in_call, other):
            last_used(store, session_id, 30, datetime.now(UTC))
        deadline = time.monotonic() + 5
        while client.get(f"/api/sessions/{other}").status_code != 404:
            assert time.monotonic() < deadline, "the unused session was not deleted"
            time.sleep(0.05)
        assert client.get(f"/api/sessions/{in_call}").json()["in_call"] is True
    # Leaving the client shut the app down, with the pruning task cancelled cleanly.
