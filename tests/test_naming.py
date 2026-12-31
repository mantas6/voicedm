"""Naming sessions after a call: the title request is the call's last chat plus one
message, nothing of it is kept, when naming is skipped or stopped, how titles are
cleaned, and the name as the API and the storage have it."""

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer_async
from test_pipeline import SERVERS, Call, Summariser, eventually

from voicedm import storage
from voicedm.app import create_app
from voicedm.config import DEFAULT_TITLE_PROMPT, Config
from voicedm.memory import asked_at_end, build_context
from voicedm.naming import (
    REASONING_TOKENS,
    TITLE_TOKENS,
    ChatEnd,
    SessionNamer,
    chat_end,
    clean_title,
)
from voicedm.storage import MIGRATIONS, SILENCE, Storage, migrate
from voicedm.upstream import Upstreams

INSTRUCTION = "Name this chat."
WINDOW = 4096


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


class FakeServer:
    """Ollama's list of loaded models and its chat API, not streamed. ``loaded`` maps
    each loaded model to its context size; ``answer`` is the title request's answer
    (a dict for ``message``, or a whole ``httpx.Response``); ``hold`` keeps it until
    set. Records the body of each chat request."""

    def __init__(self, loaded: dict[str, int], answer="Balcony vegetable garden") -> None:
        self.loaded = loaded
        self.answer = answer
        self.hold: asyncio.Event | None = None
        self.chats: list[dict] = []
        self.cancelled = False

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            models = [{"name": n, "context_length": c} for n, c in self.loaded.items()]
            return httpx.Response(200, json={"models": models})
        body = json.loads(request.content)
        self.chats.append(body)
        if self.hold:
            try:
                await self.hold.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        if isinstance(self.answer, httpx.Response):
            return self.answer
        message = self.answer if isinstance(self.answer, dict) else {"content": self.answer}
        return httpx.Response(200, json={"message": {"role": "assistant", **message}})


@asynccontextmanager
async def namer_for(store: Storage, server: FakeServer):
    async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
        namer = SessionNamer(
            store, Upstreams(SERVERS, {"tts.test": "http://tts.test"}, client), INSTRUCTION
        )
        yield namer
        await namer.close()


async def talked(store: Storage, exchanges: int = 2, **settings) -> dict:
    """A session with ``exchanges`` stored exchanges."""
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.", **settings)
    for i in range(exchanges):
        await store.add_message(session["id"], "user", f"Question {i} about the balcony?")
        await store.add_message(session["id"], "assistant", f"Answer {i}.", model="model-a")
    return session


def ended(session: dict, tokens: int = 200, **fields) -> ChatEnd:
    """A chat a call on ``session`` ended with."""
    chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]
    return ChatEnd(
        **{
            "session_id": session["id"],
            "model": "model-a",
            "server": "ollama.test",
            "context_size": WINDOW,
            "window": WINDOW,
            "keep_alive": 7200,
            "think": None,
            "messages": chat,
            "tokens": tokens,
            **fields,
        }
    )


async def name_of(store: Storage, session_id: int) -> str | None:
    return (await store.get_session(session_id))["name"]


# -- the title request is the call's chat plus one message --


@pytest.mark.parametrize(("reasoning", "think"), [("default", None), ("on", True), ("off", False)])
async def test_the_title_request_is_the_last_reply_request_plus_one_message(
    store, reasoning, think
):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.", reasoning=reasoning)
    sid = session["id"]
    # The model's own spacing, which the stored (spoken) text loses.
    written = ["*Smiles.*", "\n\nLettuce", " and herbs.\n", "Mint too."]
    async with Call(store, session, [], [["Morning sun is enough."], written]) as call:
        await call.say("What grows on a shady balcony?")
        await call.wait_for_messages(2)
        await call.say("Anything else?")
        stored = await call.wait_for_messages(4)
    last = call.ollama.requests[-1]
    end = await chat_end(sid, call.llm, call.context)
    server = FakeServer({"model-a": session["context_size"]})
    async with namer_for(store, server) as namer:
        assert await namer.name(end) == "Balcony vegetable garden"
    (body,) = server.chats
    request = body["messages"]
    # The system instruction and the messages of the last reply request, the reply as
    # the model wrote it, and the instruction: the start Ollama has cached, and one
    # message more than the next reply request would have.
    assert request[0] == {"role": "system", "content": last["system"]}
    assert request[1:-2] == last["messages"]
    assert request[-2] == {"role": "assistant", "content": "".join(written)}
    assert request[-1] == {"role": "user", "content": INSTRUCTION}
    assert request[:-1] == await call.llm.chat_request(call.context.messages)
    # With the options of the replies: what loads the model, and what renders the prompt.
    assert (body["model"], body["keep_alive"], body.get("think")) == (
        last["model"],
        last["keep_alive"],
        last["think"],
    )
    assert last["think"] is think
    assert body["options"]["num_ctx"] == last["options"]["num_ctx"]
    assert body["options"]["num_predict"] == (TITLE_TOKENS if think is False else REASONING_TOKENS)
    assert await name_of(store, sid) == "Balcony vegetable garden"
    assert (await store.get_session(sid))["title"] == "Balcony vegetable garden"

    # Nothing of it is stored as a message, nor goes into the next call's context.
    history = await store.messages(sid)
    assert history == stored
    session = await store.get_session(sid)
    async with Call(store, session, history, [["Sure."]]) as call:
        await call.say("And tomatoes?")
        await call.wait_for_messages(6)
    (first,) = call.ollama.requests
    assert first["system"] == "Be brief."
    contents = [m["content"] for m in first["messages"]]
    assert INSTRUCTION not in contents
    assert "Balcony vegetable garden" not in contents
    assert contents == [m["content"] for m in build_context(session, history)] + ["And tomatoes?"]


async def test_reasoning_written_in_the_answer_is_not_in_the_title(store):
    session = await talked(store)
    answer = {"content": "<think>A garden, so…</think>Balcony garden", "thinking": "Hmm."}
    async with namer_for(store, FakeServer({"model-a": WINDOW}, answer)) as namer:
        assert await namer.name(ended(session)) == "Balcony garden"


async def test_a_call_without_a_reply_leaves_nothing_to_name_with(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], []) as call:
        pass
    assert await chat_end(session["id"], call.llm, call.context) is None


async def test_a_summary_after_the_last_reply_leaves_nothing_to_name_with(store):
    # The summary request took the model's cache, and the switch changed the chat's
    # start: a title request would make Ollama read everything again.
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    summarise = Summariser()
    words = "with a few more words"
    replies = [[f"Answer one, {words}."], [f"Answer two, {words}."]]
    async with Call(store, session, [], replies, summarise=summarise, budget=200) as call:
        await call.say(f"First question, {words}")
        await call.wait_for_messages(2)
        assert call.llm.chat_cached is not None
        await call.say(f"Second question, {words}")
        await call.wait_for_messages(4)

        async def folded() -> bool:
            return bool(call.told) and call.told[-1]["state"] == "switched"

        await eventually(folded)
    assert await chat_end(session["id"], call.llm, call.context) is None


async def test_a_change_of_reasoning_after_the_last_reply_leaves_nothing_to_name_with(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["Hello."]]) as call:
        await call.say("Hi")
        await call.wait_for_messages(2)
        delta = call.llm.Settings(reasoning="on")
        await call.llm._update_settings(delta)
    assert await chat_end(session["id"], call.llm, call.context) is None


# -- when naming is skipped --


async def test_not_named_when_the_model_is_not_loaded(store):
    session = await talked(store)
    server = FakeServer({"model-b": WINDOW})
    async with namer_for(store, server) as namer:
        assert await namer.name(ended(session)) is None
    assert server.chats == []  # asking would load it just for a title
    assert await name_of(store, session["id"]) is None


async def test_not_named_when_the_model_was_reloaded_with_another_context_size(store):
    session = await talked(store)
    server = FakeServer({"model-a": 2 * WINDOW})
    async with namer_for(store, server) as namer:
        assert await namer.name(ended(session)) is None
    assert server.chats == []


async def test_not_named_without_room_in_the_context(store):
    session = await talked(store)
    server = FakeServer({"model-a": WINDOW})
    async with namer_for(store, server) as namer:
        assert await namer.name(ended(session, tokens=WINDOW - TITLE_TOKENS)) is None
    assert server.chats == []


async def test_the_title_may_write_no_further_than_the_end_of_the_window(store):
    session = await talked(store)
    server = FakeServer({"model-a": WINDOW})
    async with namer_for(store, server) as namer:
        await namer.name(ended(session, tokens=WINDOW - 300))
    room = 300 - -(-(len(INSTRUCTION) + 15) // 3)
    assert server.chats[0]["options"]["num_predict"] == room


async def test_not_named_with_too_little_said(store):
    session = await talked(store, exchanges=1)
    # A silence is not something said.
    await store.add_message(session["id"], "user", "[Silence]", kind=SILENCE)
    await store.add_message(session["id"], "assistant", "Still there?")
    server = FakeServer({"model-a": WINDOW})
    async with namer_for(store, server) as namer:
        assert await namer.name(ended(session)) is None
    assert server.chats == []


async def test_a_name_the_person_typed_is_never_replaced(store):
    session = await talked(store)
    await store.update_session(session["id"], name="My balcony")
    server = FakeServer({"model-a": WINDOW})
    async with namer_for(store, server) as namer:
        assert await namer.name(ended(session)) is None
    assert server.chats == []
    assert await name_of(store, session["id"]) == "My balcony"


async def test_a_name_typed_while_the_title_is_written_stays(store):
    session = await talked(store)
    server = FakeServer({"model-a": WINDOW})
    server.hold = asyncio.Event()
    async with namer_for(store, server) as namer:
        namer.call_ended(ended(session))
        await eventually(lambda: asyncio.sleep(0, bool(server.chats)))
        await store.update_session(session["id"], name="Mine")
        server.hold.set()
        await namer.wait()
    assert await name_of(store, session["id"]) == "Mine"


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "<think>Let me think about a title for this…",
        "Of course! Lettuce, spinach and chard all grow well in four hours of morning sun.",
        httpx.Response(500, json={"error": "out of memory"}),
    ],
)
async def test_an_unusable_answer_or_a_failure_leaves_the_session_unnamed(store, answer):
    session = await talked(store)
    async with namer_for(store, FakeServer({"model-a": WINDOW}, answer)) as namer:
        namer.call_ended(ended(session))
        assert namer.naming == session["id"]
        await namer.wait()
        assert namer.naming is None
    assert await name_of(store, session["id"]) is None


async def test_switched_off_names_nothing(store):
    session = await talked(store)
    server = FakeServer({"model-a": WINDOW})
    async with namer_for(store, server) as namer:
        await store.set_app_settings(name_sessions=False)
        namer.call_ended(ended(session))
        await namer.wait()
    assert server.chats == []


async def test_cancel_stops_the_title_request(store):
    session = await talked(store)
    server = FakeServer({"model-a": WINDOW})
    server.hold = asyncio.Event()
    async with namer_for(store, server) as namer:
        namer.call_ended(ended(session))
        await eventually(lambda: asyncio.sleep(0, bool(server.chats)))
        namer.cancel()
        assert namer.naming is None
        await namer.wait()
    assert server.cancelled
    assert await name_of(store, session["id"]) is None


# -- cleaning titles --


@pytest.mark.parametrize(
    ("answer", "title"),
    [
        ("Balcony vegetable garden", "Balcony vegetable garden"),
        ('"Balcony Vegetable Garden"', "Balcony Vegetable Garden"),
        ("“Growing lettuce on a balcony.”", "Growing lettuce on a balcony"),
        ("Title: Balcony garden plans.", "Balcony garden plans"),
        ("**Conversation title:** Balcony garden", "Balcony garden"),
        ("# Balcony garden\n\nThis conversation is about a garden.", "Balcony garden"),
        ("\n\n  Balcony   garden  \n", "Balcony garden"),
        ("- Balcony garden", "Balcony garden"),
        ("<think>The user wants…</think>\nBalcony garden", "Balcony garden"),
        ("…and so on.</think>Balcony garden", "Balcony garden"),
        ("What should I plant?", "What should I plant?"),
        (
            "Planning a small vegetable garden on a narrow north-facing city balcony",
            "Planning a small vegetable garden on a narrow north-facing…",
        ),
        ("", None),
        ('""', None),
        ("<think>Hmm, a title…", None),
        ("Sure! Strawberries love sun, so give them the sunniest spot you have, and water.", None),
    ],
)
def test_clean_title(answer, title):
    assert clean_title(answer) == title


def test_a_question_at_the_end_adds_the_instruction_as_a_user_message():
    chat = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert asked_at_end(chat, "T") == [*chat, {"role": "user", "content": "T"}]


def test_the_default_instruction_asks_for_a_title_not_a_reply():
    assert "do not answer it in your role" in DEFAULT_TITLE_PROMPT
    assert Config().title_prompt == DEFAULT_TITLE_PROMPT
    assert Config.from_env({"VOICEDM_TITLE_PROMPT": "Own."}).title_prompt == "Own."


# -- the name in storage and the API --


async def test_the_title_is_the_name_else_the_last_message(store):
    session = await talked(store, exchanges=1)
    sid = session["id"]
    used = (await store.get_session(sid))["updated_at"]
    assert (await store.get_session(sid))["title"] == "Answer 0."
    assert await store.name_session(sid, "Balcony") is True
    stored = await store.get_session(sid)
    assert (stored["name"], stored["title"]) == ("Balcony", "Balcony")
    assert stored["updated_at"] == used  # naming is no use of the session
    assert await store.name_session(sid, "Other") is False  # it has a name
    listed = await store.list_sessions()
    assert listed[0]["title"] == "Balcony"


async def test_older_sessions_have_no_name_and_keep_their_title(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    before = next(i for i, m in enumerate(MIGRATIONS) if "ADD COLUMN name" in m)
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:before])
    assert migrate(conn) == before
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', 'p')"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at)"
        " VALUES (1, 'user', 'Hello there', 'c')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    session = await s.get_session(1)
    assert (session["name"], session["title"], session["updated_at"]) == (None, "Hello there", "u")
    s.close()


CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


@asynccontextmanager
async def running(bot: FakeBot, handler=fake_upstreams):
    app = create_app(CONFIG, transport=httpx.MockTransport(handler), bot=bot)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
            yield client, app


async def test_a_name_can_be_typed_and_cleared():
    async with running(FakeBot()) as (client, app):
        sid = (await client.post("/api/sessions")).json()["id"]
        renamed = await client.patch(f"/api/sessions/{sid}", json={"name": "  My   garden "})
        assert (renamed.json()["name"], renamed.json()["title"]) == ("My garden", "My garden")
        listed = (await client.get("/api/sessions")).json()
        assert listed[0]["title"] == "My garden"
        cleared = await client.patch(f"/api/sessions/{sid}", json={"name": " "})
        assert (cleared.json()["name"], cleared.json()["title"]) == (None, None)
        too_long = await client.patch(f"/api/sessions/{sid}", json={"name": "x" * 101})
        assert too_long.status_code == 422


async def test_naming_is_switched_on_and_off_for_the_whole_app():
    async with running(FakeBot()) as (client, app):
        on = {
            "name_sessions": True,
            "tools": True,
            "random_messages": False,
            "random_placement": "before",
        }
        assert (await client.get("/api/app-settings")).json() == on
        off = await client.patch("/api/app-settings", json={"name_sessions": False})
        assert off.json() == {**on, "name_sessions": False}
        assert await app.state.store.app_settings() == {**on, "name_sessions": False}
        unchanged = (await client.patch("/api/app-settings", json={})).json()
        assert unchanged == {**on, "name_sessions": False}
        bad = [{"name_sessions": "no"}, {"other": True}]
        for body in bad:
            assert (await client.patch("/api/app-settings", json=body)).status_code == 422


@pytest.mark.parametrize("wanted_by", ["call", "compaction", "switched off"])
async def test_the_model_wanted_stops_naming_and_health_says_what_is_named(wanted_by):
    hold = asyncio.Event()
    asked: list[dict] = []
    loaded = {"models": [{"name": "first-model:latest", "context_length": WINDOW}]}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json=loaded)
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            if body["messages"][-1]["content"] != DEFAULT_TITLE_PROMPT:
                reply = {"role": "assistant", "content": "They talked."}
                return httpx.Response(200, json={"message": reply, "done": True})
            asked.append(body)
            await hold.wait()
        return fake_upstreams(request)

    bot = FakeBot()
    async with running(bot, handler) as (client, app):
        sid = (await client.post("/api/sessions")).json()["id"]
        store: Storage = app.state.store
        session = await talked(store)
        sid = session["id"]
        bot.chat_end = ended(session, model="first-model:latest")

        async def start_call() -> None:
            offer = await make_offer_async()
            response = await client.post("/api/offer", json={**offer, "session_id": sid})
            assert response.status_code == 200

        async def health() -> dict:
            return (await client.get("/api/health")).json()

        await start_call()
        await eventually(lambda: asyncio.sleep(0, bool(bot.calls)))
        assert (await health())["naming"] is None
        # The call ends (here by failing; a hang-up ends it the same way): the
        # session is named in the background.
        crash, bot.crash = bot.crash, asyncio.Event()
        crash.set()

        async def naming() -> bool:
            return (await health())["naming"] == {"session_id": sid}

        await eventually(naming)
        await eventually(lambda: asyncio.sleep(0, bool(asked)))
        assert asked[0]["messages"][-1] == {"role": "user", "content": DEFAULT_TITLE_PROMPT}
        # Another call starts, the person compacts the session without a call, or
        # turns naming off: the title request is stopped, and nothing is named.
        if wanted_by == "call":
            await start_call()
        elif wanted_by == "switched off":
            off = await client.patch("/api/app-settings", json={"name_sessions": False})
            assert off.status_code == 200
        else:
            compacted = await client.post(f"/api/sessions/{sid}/compact")
            assert compacted.status_code in (200, 409)
        assert (await health())["naming"] is None
        await app.state.namer.wait()
        assert (await store.get_session(sid))["name"] is None
