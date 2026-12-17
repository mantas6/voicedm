"""A call on an OpenRouter model, against the fake OpenRouter: the replies, what each
request asks for, the cost sent to the page, moving between Ollama and OpenRouter
both ways mid-call, a cut-off reply going on, and a key taken away mid-call."""

import asyncio

import httpx
import pytest
from fakes import COST, LEVELS, MANDATORY, OPENROUTER_KEY, PLAIN, FakeOpenRouter, or_error
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner
from test_pipeline import (
    OPENROUTER_CATALOGUE,
    OPENROUTER_TEST_URL,
    SENTENCE_SECONDS,
    TIMEOUT,
    Call,
    eventually,
)
from test_reasoning import FakeWhisper, walk
from test_unheard import finished, speaking, told

from voicedm.app import ActiveCall
from voicedm.bot import Bot, settings_frames
from voicedm.config import Config, Secret
from voicedm.memory import MemoryLLMService
from voicedm.openrouter import MemorySaved, OpenRouterBackend
from voicedm.storage import Storage
from voicedm.upstream import Upstreams


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


async def on_openrouter(store: Storage, model: str = PLAIN, **settings) -> dict:
    return await store.create_session(
        model, "Alpha.wav", "Be brief.", llm_server="openrouter", **settings
    )


async def test_a_call_on_openrouter_speaks_and_keeps_only_the_answer(store):
    session = await on_openrouter(store, LEVELS)
    fake = FakeOpenRouter([[("reasoning", "The user greets me."), "Hello", " there."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)
        await eventually(lambda: costed(call))
    assert [(m["role"], m["content"], m["model"]) for m in messages] == [
        ("user", "Hi", None),
        ("assistant", "Hello there.", LEVELS),
    ]
    assert [r["input"] for r in call.tts_requests] == ["Hello there."]
    (request,) = fake.chats
    assert request["model"] == LEVELS and request["stream"] is True
    assert request["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    assert request["provider"] == {"data_collection": "deny", "sort": "latency"}
    assert "reasoning" not in request and "max_tokens" not in request
    # The reasoning is counted for the page, never sent to it; the cost comes after
    # the reply's text.
    assert call.page.counts[-1] == 4
    usage = [m for m in call.page.seen if isinstance(m, dict) and m["type"] == "usage"]
    assert usage == [
        {
            "type": "usage",
            "cost": COST,
            "prompt_tokens": 120,
            "reply_tokens": 11,
            "reasoning_tokens": 4,
        }
    ]
    texts = [i for i, m in enumerate(call.page.seen) if isinstance(m, tuple)]
    assert call.page.seen.index(usage[0]) > max(texts)
    assert ollama_untouched(call)


async def costed(call: Call) -> bool:
    return any(isinstance(m, dict) and m["type"] == "usage" for m in call.page.seen)


def ollama_untouched(call: Call) -> bool:
    return call.ollama.requests == []


async def test_the_reasoning_level_and_the_fastest_provider_apply_from_the_next_turn(store):
    session = await on_openrouter(store, LEVELS, reasoning="high")
    fake = FakeOpenRouter([["One."], ["Two."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.worker.queue_frames(
            settings_frames({"reasoning": "off", "fast_provider": False})
        )
        await call.say("Second")
        await call.wait_for_messages(4)
    first, second = fake.chats
    assert (first["reasoning"], first["provider"]) == (
        {"effort": "high"},
        {"data_collection": "deny", "sort": "latency"},
    )
    assert (second["reasoning"], second["provider"]) == (
        {"effort": "none"},
        {"data_collection": "deny"},
    )


async def test_off_refused_by_a_model_that_always_reasons_is_left_out_and_told(store):
    session = await on_openrouter(store, MANDATORY, reasoning="off")
    fake = FakeOpenRouter([["One."], ["Two."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")
        await call.wait_for_messages(4)
    assert [c.get("reasoning") for c in fake.chats] == [{"enabled": False}, None, None]
    assert call.notices == [
        f"The server does not take Reasoning “Off” for the model “{MANDATORY}”, so the "
        "setting is left out and the model does what it does by default."
    ]
    assert call.reports == []


async def test_a_call_moves_from_ollama_to_openrouter_and_back(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    fake = FakeOpenRouter([["Two."]])
    replies = [["One."], ["Three."]]
    async with Call(store, session, [], replies, openrouter=fake) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.worker.queue_frames(
            settings_frames({"model": PLAIN, "llm_server": "openrouter"})
        )
        await call.say("Second")
        await call.wait_for_messages(4)
        changes = {"model": "model-b", "llm_server": "cpu.example.lan:11434"}
        await call.worker.queue_frames(settings_frames(changes))
        await call.say("Third")
        messages = await call.wait_for_messages(6)
    assert [(r["server"], r["model"]) for r in call.ollama.requests] == [
        ("ollama.test", "model-a"),
        ("cpu.example.lan:11434", "model-b"),
    ]
    # The conversation so far goes along to each server.
    (moved,) = fake.chats
    assert [m["content"] for m in moved["messages"]] == ["First", "One.", "Second"]
    assert [m["content"] for m in call.ollama.requests[1]["messages"]] == [
        "First",
        "One.",
        "Second",
        "Two.",
        "Third",
    ]
    assert [m["model"] for m in messages if m["role"] == "assistant"] == [
        "model-a",
        PLAIN,
        "model-b",
    ]


async def test_a_failure_on_openrouter_is_reported_and_the_call_goes_on(store):
    session = await on_openrouter(store)
    refusal = or_error(
        404,
        "No endpoints found matching your data policy (Free model training).",
        failed_routing_step="Filter by Data Policy",
    )
    fake = FakeOpenRouter([refusal, ["Fine."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await call.say("First")

        async def reported() -> bool:
            return bool(call.reports)

        await eventually(reported)
        await call.say("Second")
        messages = await call.wait_for_messages(3)
    assert call.reports == [
        (
            "llm",
            f"No provider of “{PLAIN}” takes requests without keeping them, so it cannot be "
            "used here. Pick another model in Settings.",
        )
    ]
    assert messages[-1]["content"] == "Fine."


async def test_a_call_whose_key_is_removed_says_a_key_is_needed(store):
    session = await on_openrouter(store)
    fake = FakeOpenRouter([["One."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await call.say("First")
        await call.wait_for_messages(2)
        call.openrouter_backend.set_key(None)  # removed in Settings

        async def reported() -> bool:
            return bool(call.reports)

        await call.say("Second")
        await eventually(reported)
    assert call.reports == [
        (
            "llm",
            f"“{PLAIN}” is an OpenRouter model, and no OpenRouter key is stored. Add one in "
            "Settings, or pick another model.",
        )
    ]
    assert len(fake.chats) == 1


# -- a cut-off reply going on --

CUT = ["Once upon a time there was a small grey cat named Miso.", " She lived above a bakery."]


async def cut_off(call: Call) -> None:
    await call.say("Tell me a story")
    await speaking(call)
    await asyncio.sleep(2.5 * SENTENCE_SECONDS)  # both sentences have been played
    await call.noise()
    await told(call, 1)


@pytest.mark.parametrize(
    ("going_on", "kept"),
    [
        # A plain model writes the space itself; a reasoning model with reasoning
        # off does not: either way the parts are joined with one.
        (" Every morning she woke up.", " Every morning she woke up."),
        ("Every morning she woke up.", " Every morning she woke up."),
    ],
)
async def test_a_cut_off_reply_goes_on_on_openrouter(store, going_on, kept):
    session = await on_openrouter(store)
    hold = asyncio.Event()  # never set
    fake = FakeOpenRouter([[*CUT, " Every", hold], [going_on], ["Bye."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await cut_off(call)
        await call.wait_for_messages(2)
        await eventually(lambda: finished(store, session["id"]))
        await call.say("Bye")
        messages = await call.wait_for_messages(4)
    first, second, third = fake.chats
    n = len(first["messages"])
    # Sent without the space at its end, which some providers refuse.
    assert second["messages"][n:] == [{"role": "assistant", "content": "".join(CUT)}]
    assert third["messages"][n] == {"role": "assistant", "content": "".join(CUT) + kept}
    assert messages[1]["content"] == "".join(CUT) + kept
    assert call.reports == []


async def test_a_reply_told_over_in_other_words_replaces_the_cut_one(store):
    session = await on_openrouter(store, MANDATORY)
    hold = asyncio.Event()  # never set
    retold = "Once to the left of the bakery, a small grey cat named Miso watched the ovens."
    fake = FakeOpenRouter([[*CUT, " Every", hold], [("reasoning", "Go on."), retold], ["Bye."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await cut_off(call)
        await call.wait_for_messages(2)
        await eventually(lambda: finished(store, session["id"]))
        await call.say("Bye")
        messages = await call.wait_for_messages(4)
    assert messages[1]["content"] == retold


async def test_a_refused_continuation_leaves_the_reply_as_it_was_without_an_error(store):
    session = await on_openrouter(store)
    hold = asyncio.Event()  # never set
    refusal = or_error(400, "This model does not take a final assistant message.")
    fake = FakeOpenRouter([[*CUT, " Every", hold], refusal, ["Bye."]])
    async with Call(store, session, [], [], openrouter=fake, server="openrouter") as call:
        await cut_off(call)
        await asyncio.sleep(0.3)
        await call.say("Bye")
        messages = await call.wait_for_messages(4)
    assert call.reports == []
    assert messages[1]["content"] == "".join(CUT)
    assert messages[1]["interrupted"]
    third = fake.chats[2]
    assert [m["content"] for m in third["messages"][-2:]] == ["".join(CUT) + " ", "Bye"]


def test_a_refusal_counts_only_as_a_refusal_of_the_request_as_put():
    from voicedm.llm import refused_request
    from voicedm.upstream import UpstreamError

    assert refused_request(UpstreamError("x", "status", 400, "bad"))
    assert refused_request(UpstreamError("x", "error", 422, "bad"))
    assert not refused_request(UpstreamError("x", "status", 429, "slow down"))
    assert not refused_request(UpstreamError("x", "unreachable"))


# -- in the call the bot builds --


async def test_a_move_to_openrouter_mid_call_loads_nothing_and_caps_the_context(store):
    """Nothing to warm up on OpenRouter, so the page is sent no warm-up for it; the
    memory budget follows the model's context length where it is below the
    session's size, and a key removed mid-call is said at once."""
    session = await store.create_session(
        "m", "v", "p", llm_server="ollama.test", context_size=65536
    )
    fake = FakeOpenRouter()
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()

    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.test":
            return await fake(request)
        return httpx.Response(404)

    http = httpx.AsyncClient(transport=httpx.MockTransport(route))
    openrouter = OpenRouterBackend(
        http,
        Secret(OPENROUTER_KEY),
        OPENROUTER_TEST_URL,
        saved=MemorySaved([OPENROUTER_CATALOGUE[PLAIN]]),
    )
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, "http://tts.test", http, backends=[openrouter]
    )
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
        await call.update_settings({"model": PLAIN, "llm_server": "openrouter"})

        async def capped() -> bool:
            return llm.settings.model == PLAIN and llm.window == 32000

        await eventually(capped)
        assert [m for m in sent if m.get("type") == "notice"] == [
            {
                "type": "notice",
                "key": "context",
                "message": f"The model “{PLAIN}” holds at most 32000 tokens of context, so "
                "the conversation is kept within that.",
            }
        ]
        assert [m for m in sent if m.get("type") == "warmup"] == []
        assert fake.requests == []  # the saved details were enough

        openrouter.set_key(None)
        await call.update_settings({"context_size": 16384})

        async def said() -> bool:
            return any(m.get("type") == "warmup" for m in sent)

        await eventually(said)
        assert [m for m in sent if m.get("type") == "warmup"] == [
            {
                "type": "warmup",
                "state": "done",
                "ollama": False,
                "errors": {
                    "ollama": f"“{PLAIN}” is an OpenRouter model, and no OpenRouter key is "
                    "stored. Add one in Settings, or pick another model."
                },
            }
        ]
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()
