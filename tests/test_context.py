"""The context size Max: the largest context the session's model was made for, as its
Ollama server reports it, resolved once per call or request and sent by every request
that uses the model; the fallback when it cannot be found; the API, and what a call
and the requests without one send."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer_async
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner

from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot
from voicedm.config import CONTEXT_FALLBACK, CONTEXT_MAX, Config
from voicedm.context import Resolved, resolve
from voicedm.memory import MemoryLLMService
from voicedm.naming import chat_end
from voicedm.storage import Storage
from voicedm.upstream import TOO_LARGE, UpstreamError, Upstreams, explain, ollama_body

TIMEOUT = 10
CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
# What /api/show says of each model of ``fakes.TAGS``, as a real Ollama does.
LIMITS = {"first-model:latest": 32768, "second-model:7b": 8192}


def shown(model: str, limit: int | None) -> dict:
    info = {"general.architecture": "llama", "llama.block_count": 32}
    if limit is not None:
        info["llama.context_length"] = limit
    return {"model_info": info, "capabilities": ["completion"]}


class FakeOllama:
    """``fakes.fake_upstreams`` with ``/api/show`` answering ``limits``, chat and
    generate requests answered, and every request recorded. ``down`` makes every
    request fail as an unreachable server does."""

    def __init__(self, limits: dict[str, int | None] | None = None) -> None:
        self.limits = dict(LIMITS if limits is None else limits)
        self.requests: list[tuple[str, dict | None]] = []
        self.down = False

    def asked(self, path: str) -> list[dict]:
        return [body for p, body in self.requests if p == path]

    @property
    def sizes(self) -> list[int]:
        """The ``num_ctx`` of each request that uses a model."""
        return [
            body["options"]["num_ctx"]
            for path, body in self.requests
            if path in ("/api/chat", "/api/generate") and body.get("keep_alive") != 0
        ]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.requests.append((path, body))
        if self.down and path.startswith("/api/"):
            raise httpx.ConnectError("connection refused", request=request)
        if path == "/api/show":
            if body["model"] not in self.limits:
                return httpx.Response(404, json={"error": f"model '{body['model']}' not found"})
            return httpx.Response(200, json=shown(body["model"], self.limits[body["model"]]))
        if path == "/api/generate":
            return httpx.Response(200, json={"model": body["model"], "done": True})
        if path == "/api/chat":
            message = {"role": "assistant", "content": "A summary."}
            return httpx.Response(200, json={"model": body["model"], "message": message})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        return fake_upstreams(request)


@asynccontextmanager
async def running(ollama: FakeOllama, bot: FakeBot | None = None):
    """The app with its lifespan, an HTTP client into it, and its store."""
    app = create_app(CONFIG, transport=httpx.MockTransport(ollama), bot=bot or FakeBot())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
            yield client, app.state.store


def upstreams_on(ollama: FakeOllama) -> tuple[Upstreams, httpx.AsyncClient]:
    http = httpx.AsyncClient(transport=httpx.MockTransport(ollama))
    servers = {"ollama.test": "http://ollama.test"}
    return Upstreams(servers, {"tts.test": "http://tts.test"}, http), http


# -- the model's limit and the resolution --


async def test_the_limit_is_the_model_s_own_context_length():
    ollama = FakeOllama({"first-model:latest": 262144, "plain:1b": None})
    upstreams, http = upstreams_on(ollama)
    async with http:
        assert await upstreams.context_limit("first-model:latest", "ollama.test") == 262144
        # A model that reports none.
        assert await upstreams.context_limit("plain:1b", "ollama.test") is None
        with pytest.raises(UpstreamError) as missing:
            await upstreams.context_limit("gone:1b", "ollama.test")
        assert missing.value.status == 404
    assert ollama.asked("/api/show") == [
        {"model": "first-model:latest"},
        {"model": "plain:1b"},
        {"model": "gone:1b"},
    ]
    # It loads nothing.
    assert ollama.sizes == []


async def test_the_architecture_s_own_key_is_taken_before_any_other():
    def handler(request: httpx.Request) -> httpx.Response:
        info = {
            "general.architecture": "arch",
            "vision.context_length": 999999,
            "arch.context_length": 131072,
        }
        return httpx.Response(200, json={"model_info": info})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    async with http:
        upstreams = Upstreams({"o": "http://o.test"}, {"t": "http://t.test"}, http)
        assert await upstreams.context_limit("m", "o") == 131072


async def test_a_fixed_size_asks_nothing_and_max_asks_the_model_s_server():
    ollama = FakeOllama()
    upstreams, http = upstreams_on(ollama)
    async with http:
        assert await resolve(upstreams, 16384, "first-model:latest", "ollama.test") == Resolved(
            16384
        )
        assert ollama.requests == []
        found = await resolve(upstreams, CONTEXT_MAX, "first-model:latest", "ollama.test")
        assert found == Resolved(32768, 32768, None)
        # Another model gives its own number, not rounded to the fixed sizes.
        ollama.limits["second-model:7b"] = 40000
        found = await resolve(upstreams, CONTEXT_MAX, "second-model:7b", "ollama.test")
        assert found == Resolved(40000, 40000, None)


async def test_max_without_a_limit_uses_the_fallback_and_says_why():
    ollama = FakeOllama({"plain:1b": None})
    upstreams, http = upstreams_on(ollama)
    async with http:
        none = await resolve(upstreams, CONTEXT_MAX, "plain:1b", "ollama.test")
        missing = await resolve(upstreams, CONTEXT_MAX, "gone:1b", "ollama.test")
        ollama.down = True
        down = await resolve(upstreams, CONTEXT_MAX, "plain:1b", "ollama.test")
    assert CONTEXT_FALLBACK == 4096
    assert none == Resolved(
        4096,
        None,
        "The largest context of the model “plain:1b” could not be found (its server "
        "reports none for it), so Max uses 4,096 tokens.",
    )
    assert missing.tokens == 4096 and "(its server does not have it)" in missing.problem
    assert down == Resolved(
        4096,
        None,
        "The largest context of the model “plain:1b” could not be found (cannot reach "
        "the language model server (Ollama)), so Max uses 4,096 tokens.",
    )


def test_no_request_can_send_max_or_another_non_number_to_ollama():
    assert ollama_body("m", 8192, 300, think=None)["options"] == {"num_ctx": 8192}
    for wrong in (CONTEXT_MAX, 0, None, "max", True):
        with pytest.raises(ValueError):
            ollama_body("m", wrong, 300, think=None)


@pytest.mark.parametrize(
    "error",
    [
        UpstreamError(
            "x",
            "status",
            500,
            "model requires more system memory (40.2 GiB) than is available (31.1 GiB)",
        ),
        UpstreamError("x", "error", detail="cudaMalloc failed: out of memory"),
        UpstreamError("x", "status", 500, "unable to allocate CUDA0 buffer"),
    ],
)
def test_a_load_that_fails_for_memory_names_the_context_size(error):
    message = explain(error, "the language model server (Ollama)", "m")
    assert message.endswith(TOO_LARGE)
    assert "Context size" in TOO_LARGE and "Settings, under Model" in TOO_LARGE


def test_other_failures_and_the_voice_server_s_say_nothing_of_the_context_size():
    other = UpstreamError("x", "status", 500, "unexpected EOF")
    assert TOO_LARGE not in explain(other, "the language model server (Ollama)", "m")
    voice = UpstreamError("x", "status", 500, "CUDA out of memory")
    assert TOO_LARGE not in explain(voice, "the voice server (Chatterbox)", "v")
    assert TOO_LARGE not in explain(UpstreamError("x", "timeout"), "the language model server")


# -- the API --


async def test_max_is_stored_as_the_choice_and_older_sessions_keep_theirs():
    ollama = FakeOllama()
    async with running(ollama) as (client, store):
        older = (await client.post("/api/sessions")).json()
        assert older["context_size"] == 4096
        sid = (await client.post("/api/sessions")).json()["id"]
        changed = await client.patch(f"/api/sessions/{sid}", json={"context_size": -1})
        assert changed.status_code == 200 and changed.json()["context_size"] == -1
        assert (await client.get(f"/api/sessions/{sid}")).json()["context_size"] == -1
        assert (await store.get_session(older["id"]))["context_size"] == 4096
        # A new session copies the choice, not a number: it follows its own model.
        copy = (await client.post("/api/sessions", json={"copy_from": sid})).json()
        assert copy["context_size"] == -1
        # Choosing it loads nothing.
        assert ollama.sizes == []


async def test_other_context_sizes_are_still_refused():
    async with running(FakeOllama()) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        for wrong in (5000, -2, 0, "max", "-1", None, True, 4096.0):
            response = await client.patch(f"/api/sessions/{sid}", json={"context_size": wrong})
            assert response.status_code == 422, wrong
        message = (await client.patch(f"/api/sessions/{sid}", json={"context_size": 5000})).json()
        assert "or -1 for the model's largest" in json.dumps(message)


async def test_the_page_is_told_what_the_context_size_comes_to():
    ollama = FakeOllama()
    async with running(ollama) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        # A fixed size: the number itself, with the model's limit beside it.
        context = (await client.get(f"/api/sessions/{sid}/context")).json()
        assert context == {
            "context_size": 4096,
            "tokens": 4096,
            "limit": 32768,
            "problem": None,
            "window": 4096,
            "usage": None,
        }
        await client.patch(f"/api/sessions/{sid}", json={"context_size": -1})
        context = (await client.get(f"/api/sessions/{sid}/context")).json()
        assert context == {
            "context_size": -1,
            "tokens": 32768,
            "limit": 32768,
            "problem": None,
            "window": 32768,
            "usage": None,
        }
        # Another model: its own number, by itself.
        await client.patch(f"/api/sessions/{sid}", json={"model": "second-model:7b"})
        context = (await client.get(f"/api/sessions/{sid}/context")).json()
        assert context == {
            "context_size": -1,
            "tokens": 8192,
            "limit": 8192,
            "problem": None,
            "window": 8192,
            "usage": None,
        }
        # The server down: the fallback, and why.
        ollama.down = True
        context = (await client.get(f"/api/sessions/{sid}/context")).json()
        assert (context["tokens"], context["limit"]) == (4096, None)
        assert context["problem"].startswith(
            "The largest context of the model “second-model:7b” could not be found (cannot reach"
        )
        assert (await client.get("/api/sessions/999/context")).status_code == 404
    assert ollama.sizes == []  # nothing was loaded to find out


async def test_during_a_call_the_page_is_told_the_call_s_own_number():
    bot = FakeBot()
    # The call found 4096 when it started (its server was down then, say).
    bot.context_tokens = 4096
    ollama = FakeOllama()
    async with running(ollama, bot) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        await client.patch(f"/api/sessions/{sid}", json={"context_size": -1})
        offer = await make_offer_async()
        assert (await client.post("/api/offer", json={**offer, "session_id": sid})).is_success
        async with asyncio.timeout(TIMEOUT):
            while bot.active is None:  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)
        context = (await client.get(f"/api/sessions/{sid}/context")).json()
        assert context == {
            "context_size": -1,
            "tokens": 4096,
            "limit": 32768,
            "problem": None,
            "window": 4096,
            "usage": None,
        }


async def test_compacting_without_a_call_sends_and_budgets_what_the_next_call_will():
    ollama = FakeOllama({"first-model:latest": 8192})
    async with running(ollama) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        await client.patch(f"/api/sessions/{sid}", json={"context_size": -1})
        for i in range(3):
            await store.add_message(sid, "user", f"Question {i}?")
            await store.add_message(sid, "assistant", f"Answer {i}.")
        done = await client.post(f"/api/sessions/{sid}/compact")
        assert done.status_code == 200, done.text
        await client.patch(f"/api/sessions/{sid}", json={"compaction": "chat"})
        await store.add_message(sid, "user", "More?")
        await store.add_message(sid, "assistant", "More.")
        await store.add_message(sid, "user", "And?")
        done = await client.post(f"/api/sessions/{sid}/compact")
        assert done.status_code == 200, done.text
    # Asked once per request, and both summaries sent that number.
    assert len(ollama.asked("/api/show")) == 2
    assert ollama.sizes == [8192, 8192]


# -- a call --


def walk(processor: FrameProcessor):
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


@asynccontextmanager
async def call_on(store: Storage, ollama: FakeOllama, session: dict):
    """The pipeline the bot builds for a call on ``session``, running; with its call,
    LLM service, memory and what it sent the page."""
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(ollama))
    servers = {"ollama.test": "http://ollama.test", "other.test": "http://other.test"}
    upstreams = Upstreams(servers, {"tts.test": "http://tts.test"}, http)
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    connection = SmallWebRTCConnection()
    sent: list[dict] = []
    connection.send_app_message = lambda message: sent.append(message["data"])
    worker, memory = await bot._prepare(connection, upstreams, store, call, tasks)
    (llm,) = [p for p in walk(worker.pipeline) if isinstance(p, MemoryLLMService)]
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        yield call, llm, memory, sent
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()


async def settled(llm: MemoryLLMService, size: int) -> None:
    async with asyncio.timeout(TIMEOUT):
        while llm.settings.context_size != size:  # noqa: ASYNC110 - no event to wait on
            await asyncio.sleep(0.01)


async def warmed(ollama: FakeOllama, count: int) -> None:
    async with asyncio.timeout(TIMEOUT):
        while len(ollama.asked("/api/generate")) < count:  # noqa: ASYNC110
            await asyncio.sleep(0.01)


@pytest.fixture
async def store(tmp_path):
    store = Storage(tmp_path / "test.db")
    yield store
    store.close()


async def test_a_call_on_max_sends_the_model_s_limit_in_every_request(store):
    ollama = FakeOllama({"m:1b": 32768, "n:1b": 8192})
    session = await store.create_session(
        "m:1b", "v", "p", ollama_server="ollama.test", context_size=CONTEXT_MAX
    )
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert llm.settings.context_size == llm.window == 32768
        assert call.context_tokens == 32768
        # The summaries send it too.
        await memory.summarise("", [{"role": "user", "content": "Hi."}])
        # And the chat a title is asked at the end of.
        llm.chat_cached = (100, 10)
        end = await chat_end(session["id"], llm, memory.context)
        assert (end.context_size, end.window) == (32768, 32768)
        # Another model: its own number, and it is loaded with that.
        await call.update_settings({"model": "n:1b", "ollama_server": "ollama.test"})
        await settled(llm, 8192)
        assert call.context_tokens == 8192
        await warmed(ollama, 1)
        # Back to the first: known in this call, so not asked again.
        asked = len(ollama.asked("/api/show"))
        await call.update_settings({"model": "m:1b", "ollama_server": "ollama.test"})
        await settled(llm, 32768)
        assert len(ollama.asked("/api/show")) == asked
        await warmed(ollama, 2)
        # A fixed size, then Max again: the number the call found before.
        ollama.down = True
        await call.update_settings({"context_size": 8192})
        await settled(llm, 8192)
        await call.update_settings({"context_size": CONTEXT_MAX})
        await settled(llm, 32768)
        assert call.context_tokens == 32768
    assert ollama.asked("/api/show") == [{"model": "m:1b"}, {"model": "n:1b"}]
    sizes = [s for s in ollama.sizes]
    assert sizes[:3] == [32768, 8192, 32768], sizes
    assert set(sizes) <= {32768, 8192}
    # No fallback was needed, so the page was told of none.
    notices = [m for m in sent if m.get("type") == "notice" and m.get("message")]
    assert notices == []


async def test_staying_on_max_does_not_reload_between_requests(store):
    """A change that leaves the number as it is sends nothing to the LLM service and
    loads nothing again."""
    ollama = FakeOllama({"m:1b": 32768})
    session = await store.create_session(
        "m:1b", "v", "p", ollama_server="ollama.test", context_size=CONTEXT_MAX
    )
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        await call.update_settings({"context_size": CONTEXT_MAX})
        await call.update_settings({"keep_alive": 300})
        async with asyncio.timeout(TIMEOUT):
            while llm.settings.keep_alive != 300:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
        assert llm.settings.context_size == 32768
        await asyncio.sleep(0.05)
    assert ollama.asked("/api/generate") == []  # no warm-up for an unchanged size


async def test_a_call_that_cannot_find_the_limit_uses_the_fallback_and_says_so(store):
    ollama = FakeOllama({"m:1b": 32768})
    ollama.down = True
    session = await store.create_session(
        "m:1b", "v", "p", ollama_server="ollama.test", context_size=CONTEXT_MAX
    )
    async with call_on(store, ollama, session) as (call, llm, memory, sent):
        assert llm.settings.context_size == call.context_tokens == CONTEXT_FALLBACK
        # The server answers again: the call keeps the number it started with.
        ollama.down = False
        await call.update_settings({"context_size": CONTEXT_MAX})
        await asyncio.sleep(0.05)
        assert llm.settings.context_size == CONTEXT_FALLBACK
        # A model it has not resolved yet gets its own number, and the notice goes.
        await call.update_settings({"model": "m:1b", "ollama_server": "other.test"})
        await settled(llm, 32768)
    notices = [m for m in sent if m.get("type") == "notice" and m.get("key") == "context-max"]
    assert notices[-1]["message"] is None
    assert any("so Max uses 4,096 tokens" in (m["message"] or "") for m in notices)
