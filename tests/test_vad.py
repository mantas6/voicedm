"""The session's speech pause: how long the user must be silent before voice
detection ends a piece of speech. Stored and copied per session, checked on change,
given to the voice detection at call start and changed in it mid-call."""

import asyncio
import sqlite3
from collections.abc import Iterator

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner

from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot, settings_frames, user_aggregator_params, vad_params
from voicedm.config import Config
from voicedm.storage import MIGRATIONS, Storage, migrate
from voicedm.upstream import Upstreams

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


async def test_version_11_database_keeps_the_pause_its_sessions_ran_with(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:11])
    assert migrate(conn) == 11
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " keep_alive) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 300)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["vad_stop_ms"], session["keep_alive"]) == (200, 300)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_pause(store):
    session = await store.create_session("m", "v", "p")
    assert session["vad_stop_ms"] == 200
    longer = await store.create_session("m", "v", "p", vad_stop_ms=800)
    assert longer["vad_stop_ms"] == 800
    changed = await store.update_session(session["id"], vad_stop_ms=600)
    assert changed["vad_stop_ms"] == 600
    assert (await store.get_session(session["id"]))["vad_stop_ms"] == 600
    assert {s["vad_stop_ms"] for s in await store.list_sessions()} == {600, 800}


# -- the setting --


def test_sessions_start_with_today_s_pause_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["vad_stop_ms"] == 200
        client.patch(f"/api/sessions/{first['id']}", json={"vad_stop_ms": 800})
        assert client.post("/api/sessions").json()["vad_stop_ms"] == 800
        client.patch(f"/api/sessions/{first['id']}", json={"vad_stop_ms": 400})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["vad_stop_ms"] == 400


@pytest.mark.parametrize("milliseconds", [200, 400, 600, 800, 1000])
def test_patch_takes_each_offered_pause(milliseconds):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"vad_stop_ms": milliseconds})
        assert response.status_code == 200
        assert response.json()["vad_stop_ms"] == milliseconds
        assert client.get(f"/api/sessions/{sid}").json()["vad_stop_ms"] == milliseconds


@pytest.mark.parametrize(
    "milliseconds", [None, 0, 100, 300, 1200, 2000, -200, 0.8, "800", 800.0, True]
)
def test_patch_rejects_any_other_pause(milliseconds):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"vad_stop_ms": milliseconds})
        assert response.status_code == 422, milliseconds
        assert client.get(f"/api/sessions/{sid}").json()["vad_stop_ms"] == 200


def test_a_pause_changed_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"vad_stop_ms": 800})
    assert bot.settings_changes == [{"vad_stop_ms": 800}]


# -- in the voice detection --


def test_only_the_pause_differs_from_pipecat_s_defaults():
    params = vad_params(800)
    assert params.stop_secs == 0.8
    defaults = VADParams()
    assert params.model_dump(exclude={"stop_secs"}) == defaults.model_dump(exclude={"stop_secs"})
    assert vad_params(200) == defaults
    assert user_aggregator_params(400).vad_analyzer.params == vad_params(400)


def test_a_change_of_pause_is_one_vad_frame_with_all_settings():
    (frame,) = settings_frames({"vad_stop_ms": 600})
    assert type(frame).__name__ == "VADParamsUpdateFrame"
    assert frame.params == vad_params(600)
    assert len(settings_frames({"vad_stop_ms": 600, "voice": "v"})) == 2


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


def walk(processor: FrameProcessor) -> Iterator[FrameProcessor]:
    """A processor and all those inside it, at any depth."""
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


async def prepare_call(store: Storage, session: dict):
    """The real call pipeline of ``session``, built by the bot as for a call, with a
    WebRTC connection that never connects."""
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    worker, memory = await bot._prepare(SmallWebRTCConnection(), upstreams, store, call, tasks)
    (aggregator,) = [p for p in walk(worker.pipeline) if isinstance(p, LLMUserAggregator)]

    async def close() -> None:
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()

    return worker, call, aggregator._params.vad_analyzer, close


async def test_a_call_starts_with_the_session_s_pause(store):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    assert session["vad_stop_ms"] == 200
    session = await store.update_session(session["id"], vad_stop_ms=800)
    _, _, analyzer, close = await prepare_call(store, session)
    try:
        assert analyzer.params == vad_params(800)
    finally:
        await close()


async def test_a_pause_changed_mid_call_reaches_the_running_analyzer(store):
    """The change goes the way a PATCH sends it (``ActiveCall.update_settings``),
    through the whole pipeline the bot builds: RTVI, the WebRTC input, speech to text
    and on to the user aggregator, whose voice detection takes the new settings."""
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    worker, call, analyzer, close = await prepare_call(store, session)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert analyzer.params == vad_params(200)
        frames_per_second = analyzer.sample_rate / analyzer.num_frames_required()
        assert analyzer._vad_stop_frames == round(0.2 * frames_per_second)

        await call.update_settings({"vad_stop_ms": 1000})
        async with asyncio.timeout(TIMEOUT):
            while analyzer.params.stop_secs != 1.0:  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)
        assert analyzer.params == vad_params(1000)
        # The silence it counts before it ends a piece of speech is the new one.
        assert analyzer._vad_stop_frames == round(1.0 * frames_per_second)
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        await close()
