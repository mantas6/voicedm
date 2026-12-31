"""How full a session's context is: the token counts Ollama gives with each reply, what
is stored of them, what the page is told during a call and by the API, and the block
in Server memory that shows it."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime

import httpx
import pytest
from fakes import FakeBot, make_offer_async
from test_context import FakeOllama, call_on, running
from test_static import client as page_client
from test_static import function_body

from voicedm import storage
from voicedm.context import window_in_effect
from voicedm.storage import MIGRATIONS, Storage, migrate

TIMEOUT = 10
SERVER = "ollama.test"


def line(**piece) -> bytes:
    return json.dumps(piece).encode() + b"\n"


class CountingOllama(FakeOllama):
    """Streams a short reply to each chat, ending with the next of ``counts``: the
    fields of the last piece. ``pieces`` go before it, as messages. ``hold`` keeps the
    end of the answers back until it is set. ``loaded`` is the context its model is
    loaded with, as ``/api/ps`` says."""

    def __init__(self, counts: list[dict], **kwargs) -> None:
        super().__init__(**kwargs)
        self.counts = list(counts)
        self.pieces: list[dict] = [{"content": "Fine."}]
        self.hold: asyncio.Event | None = None
        self.streamed = 0
        self.loaded: int | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/api/ps" and self.loaded:
            models = [{"name": "m:1b", "context_length": self.loaded}]
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/chat" and body.get("stream"):
            self.requests.append((request.url.path, body))
            return httpx.Response(200, content=self._stream())
        return super().__call__(request)

    async def _stream(self):
        for message in self.pieces:
            yield line(message={"role": "assistant", "content": "", **message}, done=False)
        self.streamed += 1
        if self.hold is not None:
            await self.hold.wait()
        yield line(message={"role": "assistant", "content": ""}, done=True, **self.counts.pop(0))


@pytest.fixture
async def store(tmp_path):
    store = Storage(tmp_path / "test.db")
    yield store
    store.close()


async def new_session(store: Storage, **settings) -> dict:
    settings = {"context_size": 8192, "ollama_server": SERVER, **settings}
    return await store.create_session("m:1b", "v", "p", **settings)


async def until(check) -> None:
    async with asyncio.timeout(TIMEOUT):
        while not check():  # noqa: ASYNC110 - no event to wait on
            await asyncio.sleep(0.01)


def told(sent: list[dict]) -> list[dict]:
    return [m["usage"] for m in sent if m.get("type") == "context-usage"]


def counts(prompt: int, reply: int) -> dict:
    return {"prompt_eval_count": prompt, "eval_count": reply}


# -- during a call --


async def test_each_reply_stores_its_counts_and_tells_the_page(store):
    ollama = CountingOllama([counts(1200, 34), counts(1300, 20)], limits={"m:1b": 32768})
    session = await new_session(store)
    before = (await store.get_session(session["id"]))["updated_at"]
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert session["context_usage"] is None and told(sent) == []
        assert await call.send_text("How are you?")
        await until(lambda: len(told(sent)) == 1)
        (usage,) = told(sent)
        at = usage.pop("at")
        assert usage == {
            "prompt": 1200,
            "reply": 34,
            "reasoned": False,
            "model": "m:1b",
            "server": SERVER,
            "asked": 8192,
            "window": 8192,
            "summary_upto": None,
        }
        assert datetime.fromisoformat(at).tzinfo is not None
        # Stored before the page is told, as the page is.
        stored = (await store.get_session(session["id"]))["context_usage"]
        assert stored == {**usage, "at": at}
        # The next reply's takes its place.
        assert await call.send_text("And now?")
        await until(lambda: len(told(sent)) == 2)
        stored = (await store.get_session(session["id"]))["context_usage"]
        assert (stored["prompt"], stored["reply"]) == (1300, 20)
    assert (await store.get_session(session["id"]))["updated_at"] >= before


async def test_a_reply_cut_off_before_its_counts_leaves_the_last_ones(store):
    ollama = CountingOllama([counts(1200, 34), counts(1400, 9)], limits={"m:1b": 32768})
    session = await new_session(store)
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert await call.send_text("How are you?")
        await until(lambda: len(told(sent)) == 1)
        ollama.hold = asyncio.Event()  # the next answer does not end
        assert await call.send_text("And now?")
        await until(lambda: ollama.streamed == 2)
    assert len(told(sent)) == 1
    assert (await store.get_session(session["id"]))["context_usage"]["prompt"] == 1200


async def test_reasoning_is_noted_as_the_next_request_leaves_it_out(store):
    ollama = CountingOllama([counts(1200, 340), counts(1250, 5)], limits={"m:1b": 32768})
    ollama.pieces = [{"thinking": "Let me think."}, {"content": "Fine."}]
    session = await new_session(store)
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert await call.send_text("How are you?")
        await until(lambda: len(told(sent)) == 1)
        ollama.pieces = [{"content": "Fine."}]
        assert await call.send_text("And now?")
        await until(lambda: len(told(sent)) == 2)
    assert [u["reasoned"] for u in told(sent)] == [True, False]


async def test_a_reply_without_a_prompt_count_is_not_counted(store):
    ollama = CountingOllama([{"eval_count": 8}, counts(1200, 34)], limits={"m:1b": 32768})
    session = await new_session(store)
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert await call.send_text("How are you?")
        await until(lambda: len(ollama.counts) == 1)
        assert await call.send_text("And now?")
        await until(lambda: told(sent))
    assert [u["prompt"] for u in told(sent)] == [1200]


async def test_a_model_loaded_with_less_than_asked_is_counted_against_that(store):
    ollama = CountingOllama([counts(1200, 34)], limits={"m:1b": None})
    session = await new_session(store)
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        llm.note_loaded_context("m:1b", 8192, 4096)  # as the warm-up does
        assert await call.send_text("How are you?")
        await until(lambda: told(sent))
    (usage,) = told(sent)
    assert (usage["asked"], usage["window"]) == (8192, 4096)


async def test_the_counts_know_the_summary_their_request_sent(store):
    ollama = CountingOllama([counts(1200, 34), counts(300, 5)], limits={"m:1b": 32768})
    session = await new_session(store, compaction_keep=0)
    sid = session["id"]
    await store.add_message(sid, "user", "Hi.")
    await store.add_message(sid, "assistant", "Hello.")
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert await call.send_text("How are you?")
        await until(lambda: told(sent))
        assert await call.compact() is None
        await memory.wait()
        upto = (await store.get_session(sid))["summary_upto"]
        assert upto is not None and llm.summary_upto == upto
        assert (await store.get_session(sid))["context_usage"]["summary_upto"] is None
        assert await call.send_text("And now?")
        await until(lambda: len(told(sent)) == 2)
    assert [u["summary_upto"] for u in told(sent)] == [None, upto]


async def test_counting_changes_nothing_of_what_the_model_is_sent(store):
    ollama = CountingOllama([counts(1200, 34), counts(1300, 20)], limits={"m:1b": 32768})
    session = await new_session(store)
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert await call.send_text("How are you?")
        await until(lambda: len(told(sent)) == 1)
        assert await call.send_text("And now?")
        await until(lambda: len(told(sent)) == 2)
    first, second = ollama.asked("/api/chat")
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assert {k: v for k, v in first.items() if k != "messages"} == {
        k: v for k, v in second.items() if k != "messages"
    }


# -- the context in effect --


def test_the_window_is_the_least_of_what_is_asked_and_what_the_model_gets():
    assert window_in_effect(8192, 32768, None, "m", SERVER) == 8192
    assert window_in_effect(16384, 8192, None, "m", SERVER) == 8192
    assert window_in_effect(16384, None, None, "m", SERVER) == 16384
    # What a call saw it loaded with counts for the same model, server and size only.
    seen = {"model": "m", "server": SERVER, "asked": 16384, "window": 4096}
    assert window_in_effect(16384, None, seen, "m", SERVER) == 4096
    assert window_in_effect(16384, 8192, seen, "m", SERVER) == 4096
    assert window_in_effect(32768, None, seen, "m", SERVER) == 32768
    assert window_in_effect(16384, None, seen, "n", SERVER) == 16384
    assert window_in_effect(16384, None, seen, "m", "other.test") == 16384


# -- the API --


USAGE = {
    "prompt": 1200,
    "reply": 34,
    "reasoned": False,
    "model": "first-model:latest",
    "server": SERVER,
    "asked": 4096,
    "window": 4096,
    "summary_upto": None,
    "at": "2026-01-01T00:00:00.000+00:00",
}


@asynccontextmanager
async def session_on(ollama: FakeOllama, bot: FakeBot | None = None):
    async with running(ollama, bot) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]

        async def context() -> dict:
            return (await client.get(f"/api/sessions/{sid}/context")).json()

        yield client, store, sid, context


async def test_a_session_without_a_reply_has_no_usage_but_a_window():
    async with session_on(FakeOllama()) as (client, store, sid, context):
        answer = await context()
        assert (answer["usage"], answer["window"]) == (None, 4096)


async def test_the_last_usage_is_given_without_a_call_and_is_not_copied():
    async with session_on(FakeOllama()) as (client, store, sid, context):
        before = await store.get_session(sid)
        await store.set_context_usage(sid, USAGE)
        # It does not count as using the session.
        assert (await store.get_session(sid))["updated_at"] == before["updated_at"]
        answer = await context()
        assert answer["usage"] == {**USAGE, "compacted": False}
        assert (await client.get(f"/api/sessions/{sid}")).json()["context_usage"] == USAGE
        copy = (await client.post("/api/sessions", json={"copy_from": sid})).json()
        assert copy["context_usage"] is None


async def test_a_compaction_since_the_last_reply_is_said():
    async with session_on(FakeOllama()) as (client, store, sid, context):
        message = await store.add_message(sid, "user", "Hi.")
        await store.set_context_usage(sid, USAGE)
        await store.set_summary(sid, "They said hi.", message["id"])
        assert (await context())["usage"]["compacted"] is True
        await store.set_context_usage(sid, {**USAGE, "summary_upto": message["id"]})
        assert (await context())["usage"]["compacted"] is False


async def test_the_window_follows_the_choice_the_model_and_max():
    async with session_on(FakeOllama()) as (client, store, sid, context):
        await store.set_context_usage(sid, USAGE)
        await client.patch(f"/api/sessions/{sid}", json={"context_size": 16384})
        assert (await context())["window"] == 16384
        # This model was made for 8192.
        await client.patch(f"/api/sessions/{sid}", json={"model": "second-model:7b"})
        answer = await context()
        assert (answer["tokens"], answer["window"]) == (16384, 8192)
        await client.patch(
            f"/api/sessions/{sid}", json={"model": "first-model:latest", "context_size": -1}
        )
        assert (await context())["window"] == 32768


async def test_during_a_call_the_window_is_the_call_s():
    bot = FakeBot()
    bot.context_tokens = 4096  # found when it started; the model's own is larger
    async with session_on(FakeOllama(), bot) as (client, store, sid, context):
        await client.patch(f"/api/sessions/{sid}", json={"context_size": -1})
        offer = await make_offer_async()
        assert (await client.post("/api/offer", json={**offer, "session_id": sid})).is_success
        await until(lambda: bot.active is not None)
        assert (await context())["window"] == 4096


async def test_usage_is_given_while_the_model_s_server_is_down():
    ollama = FakeOllama()
    async with session_on(ollama) as (client, store, sid, context):
        await store.set_context_usage(sid, USAGE)
        ollama.down = True
        answer = await context()
        assert (answer["window"], answer["usage"]["prompt"]) == (4096, 1200)


# -- storage --


def test_older_sessions_have_no_usage(tmp_path, monkeypatch):
    path = tmp_path / "voicedm.db"
    at = next(i for i, m in enumerate(MIGRATIONS) if "ADD COLUMN context_usage" in m)
    conn = sqlite3.connect(path)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "MIGRATIONS", MIGRATIONS[:at])
        migrate(conn)
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('2026-01-01', '2026-01-01', 'm', 'v', 'p')"
    )
    conn.commit()
    conn.close()

    async def read() -> dict:
        store = Storage(path)
        try:
            assert store.version == len(MIGRATIONS)
            return await store.get_session(1)
        finally:
            store.close()

    assert asyncio.run(read())["context_usage"] is None


# -- the page --


def test_server_memory_has_a_place_for_the_context_beside_refresh():
    with page_client() as c:
        page = c.get("/").text
    panel = page.split('<div id="panel-memory"', 1)[1]
    places = ('id="refresh-memory"', 'id="context-usage"', 'id="memory"')
    assert [panel.index(p) for p in places] == sorted(panel.index(p) for p in places)


def test_the_page_shows_the_context_as_a_meter_with_a_name_and_a_value():
    with page_client() as c:
        script = c.get("/app.js").text
        style = c.get("/style.css").text
    render = function_body(script, "renderContextUsage")
    assert 'meter.setAttribute("role", "meter");' in render
    for name in ("label", "valuemin", "valuemax", "valuenow", "valuetext"):
        assert f'meter.setAttribute("aria-{name}", ' in render
    assert "usage.prompt + usage.reply" in render
    # Waiting, failed and before a reply are each said, none as an empty context.
    assert '"memory-empty late", "Checking…"' in render
    assert "`Cannot check: ${error}`" in render
    assert "No finished reply counted yet." in render
    notes = function_body(script, "contextUsageNotes")
    assert "Last known, from" in notes and "relativeTime(usage.at)" in notes
    assert "usage.compacted" in notes and "usage.model !== s.model" in notes
    # Nothing of it moves, so reduced motion needs nothing.
    meter = style.split(".context-meter {", 1)[1].split(".context-note", 1)[0]
    assert "transition" not in meter and "animation" not in meter


def test_the_context_is_read_with_the_memory_and_after_each_reply():
    with page_client() as c:
        script = c.get("/app.js").text
    # At once, every 10 seconds and on Refresh, while the section is in sight.
    assert 'if (sectionInSight("memory")) refreshContext(true);' in function_body(
        script, "refreshMemory"
    )
    assert "renderContextUsage();" in function_body(script, "refreshContext")
    assert "renderContextUsage();" in function_body(script, "watchMemory")
    assert "onContextUsage(call, data.usage);" in function_body(script, "onAppMessage")
    live = function_body(script, "onContextUsage")
    assert "info.usage = usage;" in live and "renderContextUsage();" in live
