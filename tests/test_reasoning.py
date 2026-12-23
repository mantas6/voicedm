"""The session's reasoning setting: whether the model is asked to reason before it
answers (Ollama's ``think`` option). Stored and copied per session, checked on
change, sent with each reply and, only as "off", with each summary, changed mid-call,
and left out for a model that refuses it, so a call never fails because of it.

The spoken replies under each value, a refusal during a call and reasoning written
into the answer text are covered with the rest of the call in ``test_pipeline.py``.
"""

import asyncio
import json
import sqlite3
from collections.abc import Iterator

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner

from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot
from voicedm.config import Config
from voicedm.memory import MemoryLLMService, clean_summary, ollama_summariser
from voicedm.ollama_llm import InlineThinking, ReasoningCount, ThinkOption
from voicedm.storage import MIGRATIONS, Storage, migrate
from voicedm.upstream import UpstreamError, Upstreams, ollama_body, think_option, think_refused

TIMEOUT = 5.0
CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def client_for(bot: FakeBot | None = None) -> TestClient:
    transport = httpx.MockTransport(fake_upstreams)
    return TestClient(create_app(CONFIG, transport=transport, bot=bot or FakeBot()))


# -- storing it --


async def test_version_15_database_keeps_the_model_s_default(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:15])
    assert migrate(conn) == 15
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " keep_alive) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 300)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["reasoning"], session["keep_alive"]) == ("default", 300)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_reasoning(store):
    session = await store.create_session("m", "v", "p")
    assert session["reasoning"] == "default"
    quick = await store.create_session("m", "v", "p", reasoning="off")
    assert quick["reasoning"] == "off"
    changed = await store.update_session(session["id"], reasoning="on")
    assert changed["reasoning"] == "on"
    assert (await store.get_session(session["id"]))["reasoning"] == "on"
    assert {s["reasoning"] for s in await store.list_sessions()} == {"on", "off"}


# -- the setting --


def test_sessions_start_with_the_model_s_default_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["reasoning"] == "default"
        client.patch(f"/api/sessions/{first['id']}", json={"reasoning": "off"})
        assert client.post("/api/sessions").json()["reasoning"] == "off"
        client.patch(f"/api/sessions/{first['id']}", json={"reasoning": "on"})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["reasoning"] == "on"


@pytest.mark.parametrize("reasoning", ["default", "on", "off"])
def test_patch_takes_each_offered_reasoning(reasoning):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": reasoning})
        assert response.status_code == 200
        assert response.json()["reasoning"] == reasoning
        assert client.get(f"/api/sessions/{sid}").json()["reasoning"] == reasoning


@pytest.mark.parametrize("reasoning", [None, "", "ON", "Off", "auto", True, False, 1, 0])
def test_patch_rejects_any_other_reasoning(reasoning):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": reasoning})
        assert response.status_code == 422, reasoning
        assert client.get(f"/api/sessions/{sid}").json()["reasoning"] == "default"


def test_a_reasoning_changed_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"reasoning": "off"})
    assert bot.settings_changes == [{"reasoning": "off"}]


# -- the request bodies --


@pytest.mark.parametrize(("reasoning", "think"), [("default", None), ("on", True), ("off", False)])
def test_each_reasoning_gives_its_think_option_in_the_body(reasoning, think):
    body = ollama_body("m", 8192, 7200, think=think_option(reasoning), stream=True)
    base = {"model": "m", "stream": True, "keep_alive": 7200, "options": {"num_ctx": 8192}}
    # The model's default sends nothing, as before the setting.
    assert body == (base if think is None else {**base, "think": think})


def test_side_requests_only_ever_ask_not_to_reason():
    assert think_option("default", side=True) is None
    assert think_option("on", side=True) is None
    assert think_option("off", side=True) is False


async def test_a_warm_up_never_asks_to_reason():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        ups = Upstreams(
            {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
        )
        assert await ups.warm_up_model("m", None, context_size=4096, keep_alive=300) is None
    assert seen == [
        {"model": "m", "stream": False, "keep_alive": 300, "options": {"num_ctx": 4096}}
    ]


def refusal(status: int, detail: str) -> UpstreamError:
    return UpstreamError("x", "status", status, detail)


def test_a_refusal_of_the_think_option_is_told_from_other_errors():
    assert think_refused(refusal(400, '"some-model:4b" does not support thinking'))
    assert think_refused(refusal(400, "invalid think value"))
    # A model with "think" in its name that is missing, or refused for another reason.
    assert not think_refused(refusal(404, "model 'thinker:7b' not found"))
    assert not think_refused(refusal(400, '"thinker:7b" does not support tools'))
    assert not think_refused(refusal(500, "thinking failed"))
    assert not think_refused(UpstreamError("x", "error", detail="think"))
    assert not think_refused(UpstreamError("x", "unreachable"))


def test_a_value_is_dropped_once_per_model_and_server():
    told: list[str] = []
    think = ThinkOption(notify=told.append)
    assert think.value("on", "m", "a") is True
    assert think.refused(refusal(400, '"m" does not support thinking'), True, "m", "a")
    assert think.value("on", "m", "a") is None
    # Not on another server, for another model, or for the other value.
    assert think.value("on", "m", "b") is True
    assert think.value("on", "n", "a") is True
    assert think.value("off", "m", "a") is False
    # Nothing sent, or another error: nothing to drop.
    assert not think.refused(refusal(400, '"m" does not support thinking'), None, "m", "a")
    assert not think.refused(refusal(404, "model 'm' not found"), False, "m", "a")
    assert not think.refused(RuntimeError("think"), False, "m", "a")
    think.refused(refusal(400, '"m" does not support thinking'), True, "m", "a")
    assert len(told) == 1  # the page is told once


ON_LEFT_OUT = (
    "The server does not take Reasoning “On” for the model “m”, so the setting is left "
    "out and the model does what it does by default."
)
REASONS_ANYWAY = (
    "The server does not take Reasoning “On” for the model “m”, so the setting is left "
    "out; the model reasons anyway, as it does by default."
)


def test_a_refused_on_never_says_the_model_cannot_reason():
    told: list[str] = []
    think = ThinkOption(notify=told.append)
    think.refused(refusal(400, '"m" does not support thinking'), True, "m", "a")
    assert told == [ON_LEFT_OUT]
    # A model that does not reason by default changes nothing.
    think.value("on", "m", "a")
    assert told == [ON_LEFT_OUT]
    # One that does is said to, once.
    think.saw_reasoning("m", "a")
    think.saw_reasoning("m", "a")
    assert told == [ON_LEFT_OUT, REASONS_ANYWAY]
    assert think.reasoned == {("a", "m")}


def test_a_model_seen_reasoning_is_said_to_in_later_calls_and_at_once():
    dropped, reasoned = {}, set()
    first = ThinkOption(dropped=dropped, reasoned=reasoned)
    first.refused(refusal(400, '"m" does not support thinking'), True, "m", "a")
    first.saw_reasoning("m", "a")
    told: list[str] = []
    later = ThinkOption(notify=told.append, dropped=dropped, reasoned=reasoned)
    assert later.value("on", "m", "a") is None
    assert told == [REASONS_ANYWAY]
    # Seen reasoning before the refusal: the first notice says so already.
    told.clear()
    seen = ThinkOption(notify=told.append)
    seen.saw_reasoning("m", "a")
    assert told == []  # nothing was left out
    seen.refused(refusal(400, '"m" does not support thinking'), True, "m", "a")
    assert told == [REASONS_ANYWAY]


def test_a_call_with_reasoning_not_on_is_not_told_of_a_refused_on():
    dropped = {}
    ThinkOption(dropped=dropped).refused(
        refusal(400, '"m" does not support thinking'), True, "m", "a"
    )
    told: list[str] = []
    think = ThinkOption(notify=told.append, dropped=dropped)
    assert think.value("default", "m", "a") is None
    think.saw_reasoning("m", "a")
    assert told == []


# -- reasoning in the answer text --


def feed(pieces: list[str]) -> tuple[str, bool]:
    return feed_all(pieces)[:2]


def feed_all(pieces: list[str]) -> tuple[str, bool, str]:
    """The answer, whether a closing marker came unopened, and the reasoning."""
    dropped: list[str] = []
    inline = InlineThinking(dropped.append)
    text = "".join(inline.feed(piece) for piece in pieces) + inline.flush()
    return text, inline.unopened, "".join(dropped)


def test_reasoning_between_tags_is_taken_out_however_the_pieces_split():
    whole = "Well <think>hm, hm</think>Hello there."
    for cut in range(1, len(whole)):
        assert feed([whole[:cut], whole[cut:]]) == ("Well Hello there.", False), cut
    assert feed(list(whole)) == ("Well Hello there.", False)


def test_a_lone_closing_tag_ends_reasoning_in_its_piece():
    assert feed(["I should greet.\n</think>\n\nHello."]) == ("\n\nHello.", True)
    assert feed(["Hm.", "</thi", "nk>Hello."]) == ("Hm.Hello.", True)


def test_text_that_only_looks_like_a_tag_is_kept():
    assert feed(["1 <", " 2 and <th", "is> tag"]) == ("1 < 2 and <this> tag", False)
    assert feed(["Ends with <"]) == ("Ends with <", False)
    # Reasoning never closed is dropped.
    assert feed(["Hi. <think>Still thinking"]) == ("Hi. ", False)


def test_reasoning_in_a_thought_channel_is_taken_out_however_the_pieces_split():
    """The markers of a model whose template opens a "thought" channel, which Ollama
    normally takes out itself."""
    whole = "<|channel>thought\nCount the letters.<channel|>There are three."
    for cut in range(1, len(whole)):
        assert feed_all([whole[:cut], whole[cut:]]) == (
            "There are three.",
            False,
            "\nCount the letters.",
        ), cut
    assert feed(list(whole)) == ("There are three.", False)
    assert feed(["Hm, three.<chan", "nel|>Three."]) == ("Hm, three.Three.", True)
    # Each kind ends only at its own closing marker.
    assert feed(["<think>a <channel|> b</think>c"]) == ("c", False)
    # Another channel is no reasoning, but its closing marker is never answer.
    assert feed(["<|channel>other<channel|>Hi"]) == ("Hi", True)


def test_the_reasoning_dropped_is_handed_on_without_its_markers():
    pieces = ["Well <thi", "nk>hm, h", "m</think>Hi", " there. <think>more"]
    assert feed_all(pieces) == ("Well Hi there. ", False, "hm, hmmore")
    assert feed_all(["I greet.\n</think>\nHello."]) == ("\nHello.", True, "I greet.\n")


# -- counting reasoned words --


def counted(pieces: list[str]) -> int:
    count = ReasoningCount()
    for piece in pieces:
        count.add(piece)
    return count.words


def test_words_are_counted_however_the_pieces_cut_them():
    whole = "The user asks: what's 2+2? Answer — four, kindly."
    assert counted([whole]) == 8
    for cut in range(1, len(whole)):
        assert counted([whole[:cut], whole[cut:]]) == 8, cut
    assert counted(list(whole)) == 8


def test_bullets_and_dashes_are_no_words():
    assert counted(["*   Role: helper.\n    *   ", "- Tone: kind --"]) == 4
    assert counted(["  \n", "*"]) == 0


def test_the_words_dropped_from_the_text_are_counted_across_a_cut_tag():
    """A tag cut between pieces, and a word cut by it being held back."""
    whole = "Hi <think>Let me count th</think>ere."
    for cut in range(1, len(whole)):
        count = ReasoningCount()
        inline = InlineThinking(count.add)
        text = inline.feed(whole[:cut]) + inline.feed(whole[cut:]) + inline.flush()
        assert (text, count.words) == ("Hi ere.", 4), cut


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_counts_go_to_the_page_now_and_then():
    clock = Clock()
    count = ReasoningCount(interval=0.5, clock=clock)
    assert count.due() is None  # nothing reasoned yet
    count.add("*")
    assert count.due() == 0  # reasoning started: told at once, with no words yet
    count.add(" One two")
    clock.now = 0.3
    assert count.due() is None  # too soon
    clock.now = 0.6
    assert count.due() == 2
    count.add(" three")
    clock.now = 0.7
    assert count.due() is None
    assert count.due(now=True) == 3  # the answer starts: the last count at once
    assert count.due(now=True) is None  # nothing new
    clock.now = 5
    assert count.due() is None


def test_summaries_lose_reasoning_written_into_them():
    assert clean_summary("<think>Hm.</think> The user likes tea. ") == "The user likes tea."
    assert clean_summary("Let me sum up.\n</think>\n\nThe user likes tea.") == (
        "The user likes tea."
    )
    assert clean_summary("<|channel>thought\nHm.<channel|>The user likes tea.") == (
        "The user likes tea."
    )


# -- side requests --


class SideOllama:
    """Ollama answering summaries; records each request's ``think`` (None when not
    sent) and refuses the values in ``refuse``, as a real Ollama refuses
    ``think: true`` for a model it does not list as able to reason."""

    def __init__(self, content: str = "S") -> None:
        self.content = content
        self.thinks: list[bool | None] = []
        self.refuse: set[bool] = set()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.thinks.append(body.get("think"))
        if "think" in body and body["think"] in self.refuse:
            error = f'"{body["model"]}" does not support thinking'
            return httpx.Response(400, json={"error": error})
        return httpx.Response(200, json={"message": {"role": "assistant", "content": self.content}})


async def summaries(ollama: SideOllama, settings: list[str], think: ThinkOption) -> list[str]:
    """Summaries with the call's reasoning ``settings``, one after the other."""
    current = {"reasoning": settings[0]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(ollama)) as client:
        upstreams = Upstreams(
            {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, client
        )
        summarise = ollama_summariser(
            upstreams,
            lambda: "m",
            "Summarise.",
            5,
            lambda: "ollama.test",
            lambda: 4096,
            lambda: 300,
            lambda: current["reasoning"],
            think,
        )
        written = []
        for reasoning in settings:
            current["reasoning"] = reasoning  # changed mid-call
            written.append(await summarise("", [{"role": "user", "content": "Hi"}]))
    return written


async def test_summaries_ask_not_to_reason_only_when_it_is_off():
    ollama = SideOllama()
    assert await summaries(ollama, ["default", "on", "off"], ThinkOption()) == ["S"] * 3
    assert ollama.thinks == [None, None, False]


async def test_a_refused_off_on_a_summary_is_left_out_for_the_replies_too():
    ollama = SideOllama()
    ollama.refuse = {False}
    told: list[str] = []
    think = ThinkOption(notify=told.append)
    assert await summaries(ollama, ["off", "off"], think) == ["S", "S"]
    assert ollama.thinks == [False, None, None]
    assert think.value("off", "m", "ollama.test") is None  # the replies' too
    assert len(told) == 1


async def test_a_summary_written_with_reasoning_although_off_stops_asking():
    ollama = SideOllama("Let me sum up.\n</think>\n\nThe user said hi.")
    told: list[str] = []
    think = ThinkOption(notify=told.append)
    await summaries(ollama, ["off", "off"], think)
    assert ollama.thinks == [False, None]
    assert len(told) == 1


# -- in the call the bot builds --


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


def walk(processor: FrameProcessor) -> Iterator[FrameProcessor]:
    """A processor and all those inside it, at any depth."""
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


async def test_the_call_s_model_gets_the_session_s_reasoning_and_its_changes(store):
    """The change goes the way a PATCH sends it (``ActiveCall.update_settings``),
    through the whole pipeline the bot builds to the LLM service. What Ollama
    refuses of it is told to the page as a notice."""
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], reasoning="off")
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    connection = SmallWebRTCConnection()
    sent: list[dict] = []
    connection.send_app_message = sent.append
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
        assert llm.settings.reasoning == "off"
        await call.update_settings({"reasoning": "on"})
        async with asyncio.timeout(TIMEOUT):
            while llm.settings.reasoning != "on":  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)
        assert llm.settings.model == "m"  # nothing else changed, nothing reloaded
        llm.think.refused(refusal(400, '"m" does not support thinking'), True, "m", None)
        notices = [m["data"] for m in sent if m["data"].get("type") == "notice"]
        assert notices == [
            {
                "type": "notice",
                "key": "think",
                "message": "The server does not take Reasoning “On” for the model “m”, so "
                "the setting is left out and the model does what it does by default.",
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


def test_what_one_call_learnt_is_left_out_in_the_next_and_told_there_too():
    dropped = {}
    first: list[str] = []
    think = ThinkOption(notify=first.append, dropped=dropped)
    think.ignored("m", "a")
    assert think.value("off", "m", "a") is None
    assert len(first) == 1
    second: list[str] = []
    later = ThinkOption(notify=second.append, dropped=dropped)
    assert later.value("off", "m", "a") is None
    assert later.value("off", "m", "a", side=True) is None
    assert second == first  # told once in this call as well
    assert later.value("on", "m", "a") is True
