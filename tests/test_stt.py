"""The session's speech recogniser: Whisper or Parakeet. Stored and copied per session,
offered only when the server runs it, given to the call at its start (a change
mid-call waits for the next call), and Parakeet loaded on first use, with Whisper
taking over when it cannot be loaded. No model is loaded or downloaded here."""

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.frames.frames import TranscriptionFrame
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from voicedm import bot as bot_module
from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot
from voicedm.config import Config
from voicedm.storage import MIGRATIONS, Storage, migrate
from voicedm.stt import (
    PARAKEET_REPO,
    PARAKEET_REVISION,
    ParakeetLoader,
    ParakeetSTTService,
    ReportsSegments,
    SharedWhisperSTTService,
    parakeet_downloaded,
)
from voicedm.unheard import SegmentTranscribedFrame
from voicedm.upstream import Upstreams

TIMEOUT = 5.0
URLS = {"ollama_urls": ("http://ollama.test",), "chatterbox_urls": ("http://tts.test",)}
CONFIG = Config(**URLS)
NO_PARAKEET = Config(**URLS, parakeet=None)


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def client_for(bot: FakeBot | None = None, config: Config = CONFIG) -> TestClient:
    transport = httpx.MockTransport(fake_upstreams)
    return TestClient(create_app(config, transport=transport, bot=bot or FakeBot()))


# -- the server setting --


def test_parakeet_is_offered_by_default_and_can_be_switched_off():
    assert Config.from_env({}).parakeet == "fp32"
    assert Config.from_env({}).stt_engines == ("whisper", "parakeet")
    assert Config.from_env({"VOICEDM_PARAKEET": "int8"}).parakeet == "int8"
    off = Config.from_env({"VOICEDM_PARAKEET": "off"})
    assert (off.parakeet, off.stt_engines) == (None, ("whisper",))
    with pytest.raises(ValueError, match="VOICEDM_PARAKEET"):
        Config.from_env({"VOICEDM_PARAKEET": "fp16"})


def test_parakeet_is_not_offered_without_its_library(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert CONFIG.stt_engines == ("whisper",)


def test_health_lists_what_the_server_runs():
    with client_for() as client:
        assert client.get("/api/health").json()["stt_engines"] == ["whisper", "parakeet"]
    with client_for(config=NO_PARAKEET) as client:
        assert client.get("/api/health").json()["stt_engines"] == ["whisper"]


# -- storing it --


async def test_version_12_database_keeps_whisper_for_its_sessions(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:12])
    assert migrate(conn) == 12
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " vad_stop_ms) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 800)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["stt_engine"], session["vad_stop_ms"]) == ("whisper", 800)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_recogniser(store):
    session = await store.create_session("m", "v", "p")
    assert session["stt_engine"] == "whisper"
    other = await store.create_session("m", "v", "p", stt_engine="parakeet")
    assert other["stt_engine"] == "parakeet"
    changed = await store.update_session(session["id"], stt_engine="parakeet")
    assert changed["stt_engine"] == "parakeet"
    assert {s["stt_engine"] for s in await store.list_sessions()} == {"parakeet"}


# -- the setting --


def test_sessions_start_with_whisper_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["stt_engine"] == "whisper"
        client.patch(f"/api/sessions/{first['id']}", json={"stt_engine": "parakeet"})
        assert client.post("/api/sessions").json()["stt_engine"] == "parakeet"
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["stt_engine"] == "parakeet"


def test_a_recogniser_the_server_no_longer_runs_is_not_copied(tmp_path):
    config = Config(**URLS, data_dir=tmp_path)
    with client_for(config=config) as client:
        first = client.post("/api/sessions").json()
        client.patch(f"/api/sessions/{first['id']}", json={"stt_engine": "parakeet"})
    off = Config(**URLS, data_dir=tmp_path, parakeet=None)
    with client_for(config=off) as client:
        assert client.post("/api/sessions").json()["stt_engine"] == "whisper"
        # The session itself keeps what it had; its calls use Whisper (see below).
        assert client.get(f"/api/sessions/{first['id']}").json()["stt_engine"] == "parakeet"


@pytest.mark.parametrize("engine", ["whisper", "parakeet"])
def test_patch_takes_each_recogniser(engine):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"stt_engine": engine})
        assert response.status_code == 200
        assert response.json()["stt_engine"] == engine
        assert client.get(f"/api/sessions/{sid}").json()["stt_engine"] == engine


@pytest.mark.parametrize("engine", [None, "", "Parakeet", "vosk", 1, True, ["parakeet"]])
def test_patch_rejects_anything_else(engine):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"stt_engine": engine})
        assert response.status_code == 422, engine
        assert client.get(f"/api/sessions/{sid}").json()["stt_engine"] == "whisper"


def test_patch_rejects_parakeet_on_a_server_without_it():
    with client_for(config=NO_PARAKEET) as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"stt_engine": "parakeet"})
        assert response.status_code == 422
        assert "Parakeet" in response.json()["detail"]
        assert client.get(f"/api/sessions/{sid}").json()["stt_engine"] == "whisper"
        ok = client.patch(f"/api/sessions/{sid}", json={"stt_engine": "whisper"})
        assert ok.status_code == 200


def test_a_change_mid_call_is_saved_but_not_sent_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        response = client.patch(f"/api/sessions/{sid}", json={"stt_engine": "parakeet"})
        assert response.json()["stt_engine"] == "parakeet"
        client.patch(f"/api/sessions/{sid}", json={"stt_engine": "parakeet", "vad_stop_ms": 800})
    assert bot.settings_changes == [{"vad_stop_ms": 800}]


# -- in the call --


class FakeParakeet:
    """Stands in for the onnx-asr model: records what it was given."""

    def __init__(self, text: str = "hello there") -> None:
        self.text = text
        self.heard: list[tuple[np.ndarray, int]] = []

    def recognize(self, samples: np.ndarray, *, sample_rate: int) -> str:
        self.heard.append((samples, sample_rate))
        return self.text


class FakeWhisper:
    """Stands in for faster-whisper: one piece of speech and one of no speech."""

    def __init__(self) -> None:
        self.heard: list[np.ndarray] = []

    def transcribe(self, samples: np.ndarray, language: str):
        assert language == "en"
        self.heard.append(samples)
        pieces = [
            SimpleNamespace(text=" from whisper", no_speech_prob=0.1),
            SimpleNamespace(text=" (fan noise)", no_speech_prob=0.9),
        ]
        return iter(pieces), None


def loader_of(model=None, error: Exception | None = None) -> ParakeetLoader:
    def load(config: Config):
        load.threads.append(threading.get_ident())
        if error:
            raise error
        return model

    load.threads = []
    loader = ParakeetLoader(CONFIG, load=load)
    loader.load_fn = load
    return loader


def pcm(*samples: int) -> bytes:
    return np.array(samples, dtype=np.int16).tobytes()


async def transcripts(service: ParakeetSTTService, audio: bytes) -> list[str]:
    return [frame.text async for frame in service.run_stt(audio)]


async def test_parakeet_gets_16_khz_samples_and_its_text_is_the_transcript():
    model = FakeParakeet("  Turn the TV down.  ")
    service = ParakeetSTTService(loader=loader_of(model), fallback=FakeWhisper())
    assert (service.wants_wav_segments, service.segment_sample_rate) == (False, 16000)
    assert await transcripts(service, pcm(0, 16384, -32768)) == ["Turn the TV down."]
    ((samples, rate),) = model.heard
    assert rate == 16000 and samples.dtype == np.float32
    assert samples.tolist() == [0.0, 0.5, -1.0]


async def test_a_segment_parakeet_hears_nothing_in_gives_no_transcript():
    service = ParakeetSTTService(loader=loader_of(FakeParakeet("")), fallback=FakeWhisper())
    assert await transcripts(service, pcm(0, 0, 0)) == []
    service = ParakeetSTTService(loader=loader_of(FakeParakeet(" ")), fallback=FakeWhisper())
    assert await transcripts(service, pcm(0, 0, 0)) == []


@pytest.mark.parametrize("heard", ["Hello there.", ""])
async def test_each_segment_ends_with_a_frame_that_says_so(heard):
    service = ParakeetSTTService(loader=loader_of(FakeParakeet(heard)), fallback=FakeWhisper())
    pushed = []

    async def push_frame(frame, direction=None) -> None:
        pushed.append(frame)

    service.push_frame = push_frame
    await service._push_segment_frames(pcm(0, 16384))
    words = [TranscriptionFrame] if heard else []
    assert [type(frame) for frame in pushed] == [*words, SegmentTranscribedFrame]
    assert not pushed[-1].interruptible
    # Also when transcribing fails, which Pipecat reports and goes on.
    pushed.clear()
    service._model = None
    service._fallback = None
    service.engine = "whisper"
    with pytest.raises(AttributeError):
        await service._push_segment_frames(pcm(0, 16384))
    assert [type(frame) for frame in pushed] == [SegmentTranscribedFrame]
    assert issubclass(SharedWhisperSTTService, ReportsSegments)


async def test_parakeet_is_loaded_once_off_the_event_loop_and_shared():
    loader = loader_of(FakeParakeet())
    first = ParakeetSTTService(loader=loader, fallback=FakeWhisper())
    second = ParakeetSTTService(loader=loader, fallback=FakeWhisper())
    assert not loader.loaded
    await asyncio.gather(first.prepare(), second.prepare(), transcripts(first, pcm(1)))
    assert loader.loaded
    assert len(loader.load_fn.threads) == 1
    assert loader.load_fn.threads[0] != threading.get_ident()
    assert first._model is second._model is not None


async def test_when_parakeet_cannot_be_loaded_whisper_takes_over_and_the_page_is_told():
    told: list[str] = []
    whisper = FakeWhisper()
    loader = loader_of(error=OSError("no network"))
    service = ParakeetSTTService(loader=loader, fallback=whisper, on_fallback=told.append)
    await service.prepare()
    assert service.engine == "whisper"
    assert len(told) == 1 and "no network" in told[0] and "uses Whisper" in told[0]
    # Speech Whisper takes for no speech is left out, as Pipecat's service does.
    assert await transcripts(service, pcm(0, 16384)) == ["from whisper"]
    assert await transcripts(service, pcm(0, 16384)) == ["from whisper"]
    assert len(told) == 1 and len(loader.load_fn.threads) == 1
    assert whisper.heard[0].tolist() == [0.0, 0.5]


async def test_a_failed_load_is_tried_again_by_the_next_call():
    loader = loader_of(error=OSError("no network"))
    await ParakeetSTTService(loader=loader, fallback=FakeWhisper()).prepare()
    # The same loader, and this time the model loads.
    model = FakeParakeet()
    loader._load = lambda config: model
    service = ParakeetSTTService(loader=loader, fallback=FakeWhisper())
    await service.prepare()
    assert (service.engine, service._model) == ("parakeet", model)


def test_nothing_is_on_disk_before_the_first_download(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not parakeet_downloaded(Config(**URLS, data_dir=tmp_path))


def test_a_download_of_the_other_build_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    name = "models--" + PARAKEET_REPO.replace("/", "--")
    snapshot = tmp_path / "models" / name / "snapshots" / PARAKEET_REVISION
    snapshot.mkdir(parents=True)
    for file in ("config.json", "vocab.txt", "encoder-model.int8.onnx"):
        (snapshot / file).write_text("x")
    int8 = Config(**URLS, data_dir=tmp_path, parakeet="int8")
    assert not parakeet_downloaded(int8)
    (snapshot / "decoder_joint-model.int8.onnx").write_text("x")
    assert parakeet_downloaded(int8)
    assert not parakeet_downloaded(Config(**URLS, data_dir=tmp_path, parakeet="fp32"))


def walk(processor: FrameProcessor) -> Iterator[FrameProcessor]:
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


async def prepare_call(store: Storage, session: dict, config: Config, loader, monkeypatch):
    """The real call pipeline of ``session``, built by the bot as for a call; returns
    its speech-to-text service, what the bot sent the page, a way to connect the
    client and a way to clean up."""
    transports = []

    class Transport(bot_module.SmallWebRTCTransport):
        def __init__(self, **kwargs) -> None:
            super().__init__(**kwargs)
            transports.append(self)

    monkeypatch.setattr(bot_module, "SmallWebRTCTransport", Transport)
    bot = Bot(config)
    bot.whisper = FakeWhisper()
    if bot.parakeet is not None:
        bot.parakeet = loader
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    connection = SmallWebRTCConnection()
    sent: list[dict] = []
    connection.send_app_message = lambda message: sent.append(message["data"])
    tasks: set[asyncio.Task] = set()
    worker, memory = await bot._prepare(connection, upstreams, store, call, tasks)
    (service,) = [p for p in walk(worker.pipeline) if "STTService" in type(p).__name__]

    async def connect() -> None:
        await transports[0]._call_event_handler("on_client_connected", None)

    async def close() -> None:
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()

    return service, sent, connect, close


async def eventually(check) -> None:
    async with asyncio.timeout(TIMEOUT):
        while not check():  # noqa: ASYNC110 - polling what the bot sent
            await asyncio.sleep(0.01)


@pytest.mark.parametrize(
    ("engine", "kind"), [("whisper", SharedWhisperSTTService), ("parakeet", ParakeetSTTService)]
)
async def test_a_call_starts_with_the_session_s_recogniser(store, monkeypatch, engine, kind):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], stt_engine=engine)
    loader = loader_of(FakeParakeet())
    service, _, _, close = await prepare_call(store, session, CONFIG, loader, monkeypatch)
    try:
        assert type(service) is kind
        assert not loader.loaded  # not before the call connects
    finally:
        await close()


async def test_a_call_loads_parakeet_as_part_of_its_warm_up(store, monkeypatch, tmp_path):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], stt_engine="parakeet")
    model = FakeParakeet()
    loader = loader_of(model)
    config = Config(**URLS, data_dir=tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    service, sent, connect, close = await prepare_call(store, session, config, loader, monkeypatch)
    try:
        await connect()
        await eventually(lambda: any(m.get("state") == "done" for m in sent))
        warming = [m for m in sent if m.get("state") == "warming"]
        # Nothing on disk yet: the page is told the model is being downloaded.
        assert "stt-download" in warming[0]["pending"]
        done = next(m for m in sent if m.get("state") == "done")
        assert done["stt-download"] is True and "stt-download" not in done["errors"]
        assert service._model is model and loader.loaded
        assert not [m for m in sent if m["type"] == "notice" and m.get("key") == "stt"]
    finally:
        await close()


async def test_a_call_falls_back_to_whisper_with_a_notice(store, monkeypatch, tmp_path):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], stt_engine="parakeet")
    loader = loader_of(error=RuntimeError("bad model file"))
    config = Config(**URLS, data_dir=tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    service, sent, connect, close = await prepare_call(store, session, config, loader, monkeypatch)
    try:
        await connect()
        await eventually(lambda: any(m.get("state") == "done" for m in sent))
        (notice,) = [m for m in sent if m["type"] == "notice" and m.get("key") == "stt"]
        assert "bad model file" in notice["message"] and "Whisper" in notice["message"]
        assert service.engine == "whisper"
        frames = [f async for f in service.run_stt(pcm(0, 100))]
        assert [f.text for f in frames if isinstance(f, TranscriptionFrame)] == ["from whisper"]
    finally:
        await close()


async def test_a_parakeet_session_on_a_server_without_it_uses_whisper(store, monkeypatch):
    session = await store.create_session("m", "v", "p", ollama_server="ollama.test")
    session = await store.update_session(session["id"], stt_engine="parakeet")
    loader = loader_of(FakeParakeet())
    service, sent, connect, close = await prepare_call(
        store, session, NO_PARAKEET, loader, monkeypatch
    )
    try:
        assert type(service) is SharedWhisperSTTService
        await connect()
        await eventually(lambda: any(m["type"] == "notice" for m in sent))
        (notice,) = [m for m in sent if m["type"] == "notice" and m.get("key") == "stt"]
        assert "not available" in notice["message"]
        assert not loader.load_fn.threads
    finally:
        await close()
