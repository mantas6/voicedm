"""The session's speech detection level: how easily voice detection takes a sound for
the user's speech. Stored and copied per session, checked on change, given to the
voice detection at call start and changed in it mid-call, together with the pause."""

import asyncio
import sqlite3

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.workers.runner import WorkerRunner
from test_vad import prepare_call

from voicedm import storage
from voicedm.app import create_app
from voicedm.bot import settings_frames, user_aggregator_params, vad_params
from voicedm.config import DEFAULT_VAD_LEVEL, VAD_LEVELS, Config
from voicedm.storage import MIGRATIONS, Storage, migrate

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


# -- the levels --


def test_the_default_level_is_exactly_today_s_voice_detection():
    assert DEFAULT_VAD_LEVEL == "normal"
    assert vad_params() == VADParams()
    assert vad_params(200, DEFAULT_VAD_LEVEL) == VADParams()


def test_each_level_asks_more_than_the_one_before():
    levels = list(VAD_LEVELS.values())
    assert list(VAD_LEVELS) == ["normal", "lower", "lowest"]
    for easier, harder in zip(levels, levels[1:], strict=False):
        assert harder["confidence"] > easier["confidence"]
        assert harder["min_volume"] > easier["min_volume"]
        assert harder["start_secs"] >= easier["start_secs"]


@pytest.mark.parametrize("level", list(VAD_LEVELS))
def test_a_level_changes_only_its_settings_and_keeps_the_pause(level):
    params = vad_params(800, level)
    assert params == VADParams(stop_secs=0.8, **VAD_LEVELS[level])
    assert user_aggregator_params(800, level).vad_analyzer.params == params


# -- storing it --


async def test_older_sessions_get_the_normal_level(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    before = next(i for i, m in enumerate(MIGRATIONS) if "ADD COLUMN vad_level" in m)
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
    assert (session["vad_level"], session["vad_stop_ms"]) == ("normal", 800)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_level(store):
    session = await store.create_session("m", "v", "p")
    assert session["vad_level"] == "normal"
    other = await store.create_session("m", "v", "p", vad_level="lowest")
    assert other["vad_level"] == "lowest"
    changed = await store.update_session(session["id"], vad_level="lower")
    assert changed["vad_level"] == "lower"
    assert (await store.get_session(session["id"]))["vad_level"] == "lower"
    assert {s["vad_level"] for s in await store.list_sessions()} == {"lower", "lowest"}


# -- the setting --


def test_sessions_start_at_normal_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["vad_level"] == "normal"
        client.patch(f"/api/sessions/{first['id']}", json={"vad_level": "lowest"})
        assert client.post("/api/sessions").json()["vad_level"] == "lowest"
        client.patch(f"/api/sessions/{first['id']}", json={"vad_level": "lower"})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["vad_level"] == "lower"


@pytest.mark.parametrize("level", list(VAD_LEVELS))
def test_patch_takes_each_level(level):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"vad_level": level})
        assert response.status_code == 200
        assert response.json()["vad_level"] == level
        assert client.get(f"/api/sessions/{sid}").json()["vad_level"] == level


@pytest.mark.parametrize("level", [None, "", "Normal", "low", "highest", 1, 0.8, True, ["lower"]])
def test_patch_rejects_any_other_level(level):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"vad_level": level})
        assert response.status_code == 422, level
        assert client.get(f"/api/sessions/{sid}").json()["vad_level"] == "normal"


def test_a_level_changed_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"vad_level": "lower"})
    assert bot.settings_changes == [{"vad_level": "lower"}]


# -- in the voice detection --


def test_a_change_is_one_vad_frame_with_both_settings():
    (frame,) = settings_frames({"vad_level": "lowest", "vad_stop_ms": 600})
    assert type(frame).__name__ == "VADParamsUpdateFrame"
    assert frame.params == vad_params(600, "lowest")
    (frame,) = settings_frames({"vad_level": "lower"})
    assert frame.params == vad_params(vad_level="lower")


async def test_a_call_starts_with_the_session_s_level(store):
    session = await store.create_session(
        "m", "v", "p", ollama_server="ollama.test", vad_stop_ms=600, vad_level="lowest"
    )
    _, _, analyzer, close = await prepare_call(store, session)
    try:
        assert analyzer.params == vad_params(600, "lowest")
    finally:
        await close()


async def test_a_level_changed_mid_call_reaches_the_running_analyzer_with_the_pause(store):
    """A change of level keeps the pause the call has, and a later change of pause
    keeps the level: each update replaces all of the analyzer's settings."""
    session = await store.create_session(
        "m", "v", "p", ollama_server="ollama.test", vad_stop_ms=800
    )
    worker, call, analyzer, close = await prepare_call(store, session)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    async def until(params: VADParams) -> None:
        async with asyncio.timeout(TIMEOUT):
            while analyzer.params != params:  # noqa: ASYNC110 - no event to wait on
                await asyncio.sleep(0.01)

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert analyzer.params == vad_params(800, "normal")

        await call.update_settings({"vad_level": "lowest"})
        await until(vad_params(800, "lowest"))
        await call.update_settings({"vad_stop_ms": 400})
        await until(vad_params(400, "lowest"))
        await call.update_settings({"vad_level": "normal"})
        await until(vad_params(400, "normal"))
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        await close()
