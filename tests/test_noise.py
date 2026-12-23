"""Noise suppression on the server: RNNoise on the caller's audio before speech
detection and recognition. Stored and copied per session, offered only where the
server has the library, given to the call at its start and switched in it mid-call."""

import asyncio
import importlib.util
import sqlite3
from collections.abc import Iterator

import httpx
import numpy as np
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.frames.frames import FilterEnableFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner

from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot, settings_frames
from voicedm.config import DEFAULT_NOISE_FILTER, Config
from voicedm.noise import NoiseFilter
from voicedm.storage import MIGRATIONS, Storage, migrate
from voicedm.upstream import Upstreams

TIMEOUT = 5.0
RATE = 16000
CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


@pytest.fixture
def without_rnnoise(monkeypatch):
    """A server installed without RNNoise's library."""
    real = importlib.util.find_spec
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name, *a: None if name == "pyrnnoise" else real(name)
    )


def client_for(bot: FakeBot | None = None) -> TestClient:
    transport = httpx.MockTransport(fake_upstreams)
    return TestClient(create_app(CONFIG, transport=transport, bot=bot or FakeBot()))


# -- storing it --


async def test_older_sessions_get_the_default(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    before = next(i for i, m in enumerate(MIGRATIONS) if "ADD COLUMN noise_filter" in m)
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:before])
    assert migrate(conn) == before
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " vad_stop_ms) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 800)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert session["noise_filter"] is DEFAULT_NOISE_FILTER
    assert (session["vad_stop_ms"], session["updated_at"]) == (800, "u")
    s.close()


async def test_a_session_stores_its_setting(store):
    session = await store.create_session("m", "v", "p")
    assert session["noise_filter"] is DEFAULT_NOISE_FILTER
    other = await store.create_session("m", "v", "p", noise_filter=not DEFAULT_NOISE_FILTER)
    assert other["noise_filter"] is not DEFAULT_NOISE_FILTER
    changed = await store.update_session(session["id"], noise_filter=not DEFAULT_NOISE_FILTER)
    assert changed["noise_filter"] is not DEFAULT_NOISE_FILTER
    assert {s["noise_filter"] for s in await store.list_sessions()} == {not DEFAULT_NOISE_FILTER}


# -- the setting --


def test_the_server_says_whether_it_can_take_noise_out():
    with client_for() as client:
        assert client.get("/api/health").json()["noise_filter"] is True


def test_without_the_library_the_server_says_it_cannot(without_rnnoise):
    assert CONFIG.noise_filter is False
    with client_for() as client:
        assert client.get("/api/health").json()["noise_filter"] is False


def test_sessions_start_with_the_default_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["noise_filter"] is DEFAULT_NOISE_FILTER
        changed = not DEFAULT_NOISE_FILTER
        client.patch(f"/api/sessions/{first['id']}", json={"noise_filter": changed})
        assert client.post("/api/sessions").json()["noise_filter"] is changed
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["noise_filter"] is changed


@pytest.mark.parametrize("on", [True, False])
def test_patch_takes_on_and_off(on):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"noise_filter": on})
        assert response.status_code == 200
        assert response.json()["noise_filter"] is on
        assert client.get(f"/api/sessions/{sid}").json()["noise_filter"] is on


@pytest.mark.parametrize("value", [None, 0, 1, "on", "true", [True]])
def test_patch_rejects_anything_else(value):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"noise_filter": value})
        assert response.status_code == 422, value
        assert client.get(f"/api/sessions/{sid}").json()["noise_filter"] is DEFAULT_NOISE_FILTER


def test_patch_cannot_turn_it_on_without_the_library(without_rnnoise):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"noise_filter": False})
        response = client.patch(f"/api/sessions/{sid}", json={"noise_filter": True})
        assert response.status_code == 422
        assert "noise" in response.json()["detail"]
        assert client.get(f"/api/sessions/{sid}").json()["noise_filter"] is False


def test_a_change_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"noise_filter": True})
        client.patch(f"/api/sessions/{sid}", json={"noise_filter": False})
    assert bot.settings_changes == [{"noise_filter": True}, {"noise_filter": False}]


def test_a_change_is_one_filter_frame():
    (frame,) = settings_frames({"noise_filter": False})
    assert isinstance(frame, FilterEnableFrame) and frame.enable is False
    (frame,) = settings_frames({"noise_filter": True})
    assert frame.enable is True
    assert len(settings_frames({"noise_filter": True, "vad_stop_ms": 400})) == 2


# -- the filter --


def speech_like(seconds: float, seed: int = 1) -> bytes:
    """A voiced, wavering tone with noise on it, as 16-bit PCM at 16 kHz."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    voice = sum(np.sin(2 * np.pi * k * 140 * t) / k for k in range(1, 8))
    voice *= 0.5 + 0.5 * np.sin(2 * np.pi * 3 * t) ** 2
    hiss = rng.standard_normal(len(t)) * 0.3
    return (np.clip(0.2 * (voice + hiss), -1, 1) * 32767).astype(np.int16).tobytes()


def chunks(audio: bytes, ms: int = 20) -> Iterator[bytes]:
    size = RATE * ms // 1000 * 2
    for i in range(0, len(audio), size):
        yield audio[i : i + size]


async def through(noise_filter: NoiseFilter, audio: bytes) -> bytes:
    return b"".join([await noise_filter.filter(chunk) for chunk in chunks(audio)])


async def test_a_filter_started_off_passes_the_audio_untouched():
    noise_filter = NoiseFilter(enabled=False)
    await noise_filter.start(RATE)
    audio = speech_like(1.0)
    try:
        assert [await noise_filter.filter(c) for c in chunks(audio)] == list(chunks(audio))
    finally:
        await noise_filter.stop()


async def test_a_filter_takes_noise_out_and_is_switched_by_the_frame():
    noise_filter = NoiseFilter(enabled=True)
    await noise_filter.start(RATE)
    audio = speech_like(2.0)
    try:
        filtered = await through(noise_filter, audio)
        # Held back in 10 ms frames of RNNoise and its resamplers: a little shorter,
        # and different.
        assert len(audio) - len(filtered) < RATE * 2 * 0.05
        assert filtered != audio[: len(filtered)]

        await noise_filter.process_frame(FilterEnableFrame(enable=False))
        assert noise_filter.enabled is False
        assert await through(noise_filter, audio) == audio

        await noise_filter.process_frame(FilterEnableFrame(enable=True))
        assert noise_filter.enabled is True
        again = await through(noise_filter, audio)
        assert again and again != audio[: len(again)]
    finally:
        await noise_filter.stop()


async def test_white_noise_comes_out_much_quieter():
    rng = np.random.default_rng(3)
    noise = (rng.standard_normal(RATE * 2) * 3000).astype(np.int16).tobytes()
    noise_filter = NoiseFilter(enabled=True)
    await noise_filter.start(RATE)
    try:
        filtered = await through(noise_filter, noise)
    finally:
        await noise_filter.stop()

    def level(pcm: bytes) -> float:
        # the second half: RNNoise has learnt the noise by then
        samples = np.frombuffer(pcm, np.int16)[len(pcm) // 4 :].astype(np.float64)
        return float(np.sqrt(np.mean(samples**2)))

    assert level(filtered) < level(noise) / 10


# -- in the call --


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


def walk(processor: FrameProcessor) -> Iterator[FrameProcessor]:
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


async def prepare_call(store: Storage, session: dict):
    """The real call pipeline of ``session``, with a connection that never connects;
    gives the input transport's audio filter."""
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    worker, memory = await bot._prepare(SmallWebRTCConnection(), upstreams, store, call, tasks)
    (transport,) = [p for p in walk(worker.pipeline) if isinstance(p, BaseInputTransport)]

    async def close() -> None:
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()

    return worker, call, transport._params.audio_in_filter, close


@pytest.mark.parametrize("on", [True, False])
async def test_a_call_starts_with_the_session_s_setting(store, on):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], noise_filter=on)
    _, _, noise_filter, close = await prepare_call(store, session)
    try:
        assert isinstance(noise_filter, NoiseFilter)
        assert noise_filter.enabled is on
    finally:
        await close()


async def test_a_call_on_a_server_without_the_library_has_no_filter(store, without_rnnoise):
    session = await store.create_session(
        "m", "v", "p", ollama_server="ollama.test", noise_filter=True
    )
    _, call, noise_filter, close = await prepare_call(store, session)
    try:
        assert noise_filter is None
    finally:
        await close()


async def test_a_change_mid_call_reaches_the_running_filter(store):
    """The change goes the way a PATCH sends it (``ActiveCall.update_settings``),
    through the pipeline the bot builds to the WebRTC input, which hands it to its
    filter."""
    session = await store.create_session(
        "m", "v", "p", ollama_server="ollama.test", noise_filter=False
    )
    worker, call, noise_filter, close = await prepare_call(store, session)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert noise_filter.enabled is False

        await call.update_settings({"noise_filter": True})
        async with asyncio.timeout(TIMEOUT):
            while not noise_filter.enabled:  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)
        audio = speech_like(0.5)
        assert await through(noise_filter, audio) != audio

        await call.update_settings({"noise_filter": False})
        async with asyncio.timeout(TIMEOUT):
            while noise_filter.enabled:  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        await close()
