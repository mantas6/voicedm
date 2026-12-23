"""Several Chatterbox servers: each session speaks with one of them (the first by
default), its voice is one of that server's, and a call moves to another one picked
mid-call from its next reply."""

import asyncio
import io
import json
import sqlite3
import wave
from dataclasses import replace

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.frames.frames import ErrorFrame, TTSUpdateSettingsFrame

from voicedm.app import create_app
from voicedm.bot import ErrorReporter, settings_frames, tts_gave_up
from voicedm.config import Config
from voicedm.storage import MIGRATIONS, Storage
from voicedm.tts_chatterbox import ChatterboxTTSService
from voicedm.upstream import Upstreams

A, B, DOWN = "tts-a.test:8004", "tts-b.test:8004", "tts-down.test:8004"
CONFIG = Config(
    ollama_urls=("http://ollama.test",),
    chatterbox_urls=(f"http://{A}", f"http://{B}/", f"http://{DOWN}"),
)
# Each server has voices of its own; "Shared.wav" is on both.
VOICES = {"tts-a.test": ["Alpha.wav", "Shared.wav"], "tts-b.test": ["Beta.wav", "Shared.wav"]}


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def voice_servers(request: httpx.Request) -> httpx.Response:
    """``CONFIG``: two Chatterbox servers with their own voices, a third that is down,
    and one Ollama server."""
    if request.url.host == "tts-down.test":
        raise httpx.ConnectError("connection refused", request=request)
    if request.url.path == "/v1/audio/voices":
        return httpx.Response(200, json={"voices": VOICES[request.url.host]})
    return fake_upstreams(request)


def client_for(bot: FakeBot | None = None, config: Config = CONFIG, handler=voice_servers):
    app = create_app(config, transport=httpx.MockTransport(handler), bot=bot or FakeBot())
    return TestClient(app)


# -- the API --


def test_a_first_session_speaks_with_the_first_server_and_its_first_voice():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        return voice_servers(request)

    with client_for(handler=handler) as client:
        session = client.post("/api/sessions").json()
    assert (session["chatterbox_server"], session["voice"]) == (A, "Alpha.wav")
    assert "tts-b.test" not in asked  # only the first server is asked


def test_a_single_server_session_stores_it():
    config = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
    with client_for(config=config, handler=fake_upstreams) as client:
        session = client.post("/api/sessions").json()
    assert (session["chatterbox_server"], session["voice"]) == ("tts.test", "Alpha.wav")


def test_the_voices_of_one_server_are_listed():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        return voice_servers(request)

    with client_for(handler=handler) as client:
        assert client.get("/api/voices").json() == ["Alpha.wav", "Shared.wav"]  # the first
        assert client.get("/api/voices", params={"server": B}).json() == ["Beta.wav", "Shared.wav"]
        unknown = client.get("/api/voices", params={"server": "other.test:8004"})
        assert unknown.status_code == 404
        assert unknown.json()["detail"] == "No voice server is called “other.test:8004”."
        down = client.get("/api/voices", params={"server": DOWN})
    assert down.status_code == 502
    assert down.json()["detail"] == f"Cannot reach the voice server (Chatterbox) at {DOWN}."
    # Each request asked only its own server.
    assert asked == ["tts-a.test", "tts-b.test", "tts-down.test"]


def test_a_single_server_is_named_as_before_in_errors():
    config = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with client_for(config=config, handler=handler) as client:
        down = client.get("/api/voices")
    assert down.json()["detail"] == "Cannot reach the voice server (Chatterbox)."


def test_a_server_that_has_the_voice_keeps_it():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"voice": "Shared.wav"})
        moved = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
    assert moved.status_code == 200, moved.text
    assert (moved.json()["chatterbox_server"], moved.json()["voice"]) == (B, "Shared.wav")


def test_a_server_without_the_voice_gives_the_session_its_first_voice():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        moved = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
        back = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": A})
    assert (moved.json()["chatterbox_server"], moved.json()["voice"]) == (B, "Beta.wav")
    assert (back.json()["chatterbox_server"], back.json()["voice"]) == (A, "Alpha.wav")


def test_a_server_without_the_voice_prefers_the_configured_default_voice():
    config = replace(CONFIG, default_voice="Shared.wav")
    with client_for(config=config) as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"voice": "Alpha.wav"})
        moved = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
    assert moved.json()["voice"] == "Shared.wav"


def test_a_voice_is_checked_on_the_server_sent_with_it_else_on_the_session_s():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]

        def patch(body: dict):
            return client.patch(f"/api/sessions/{sid}", json=body)

        wrong = patch({"voice": "Beta.wav"})  # the session speaks with A
        assert wrong.status_code == 422
        assert wrong.json()["detail"] == f"The voice “Beta.wav” is not available on {A}."
        both = patch({"voice": "Beta.wav", "chatterbox_server": B})
        assert both.status_code == 200
        assert (both.json()["chatterbox_server"], both.json()["voice"]) == (B, "Beta.wav")
        assert patch({"voice": "Alpha.wav", "chatterbox_server": B}).status_code == 422
        unknown = patch({"chatterbox_server": "other.test:8004"})
        assert unknown.status_code == 422
        assert unknown.json()["detail"] == "No voice server is called “other.test:8004”."
        assert patch({"chatterbox_server": None}).status_code == 422
        assert patch({"chatterbox_server": ""}).status_code == 422
        session = client.get(f"/api/sessions/{sid}").json()
    assert (session["chatterbox_server"], session["voice"]) == (B, "Beta.wav")


def test_a_server_that_cannot_be_asked_is_stored_with_the_voice_kept():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        moved = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": DOWN})
    assert moved.status_code == 200
    assert (moved.json()["chatterbox_server"], moved.json()["voice"]) == (DOWN, "Alpha.wav")


def test_a_server_with_no_voices_is_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "tts-b.test" and request.url.path == "/v1/audio/voices":
            return httpx.Response(200, json={"voices": []})
        return voice_servers(request)

    with client_for(handler=handler) as client:
        sid = client.post("/api/sessions").json()["id"]
        refused = client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
        session = client.get(f"/api/sessions/{sid}").json()
    assert refused.status_code == 422
    assert refused.json()["detail"] == (
        f"On the voice server (Chatterbox) at {B}, no voices are offered."
    )
    assert session["chatterbox_server"] == A


def test_a_new_session_speaks_with_the_server_of_the_one_it_copies():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
        copy = client.post("/api/sessions", json={"copy_from": sid}).json()
    assert (copy["chatterbox_server"], copy["voice"]) == (B, "Beta.wav")


def test_a_session_whose_server_was_removed_speaks_with_the_first(tmp_path):
    """Its stored server stays (it comes back if the server does); everything that
    uses it goes to the first one, and a copy takes the first one."""
    config = replace(CONFIG, data_dir=tmp_path)
    with client_for(config=config) as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"voice": "Beta.wav", "chatterbox_server": B})
    removed = replace(config, chatterbox_urls=(f"http://{A}",))
    with client_for(config=removed) as client:
        session = client.get(f"/api/sessions/{sid}").json()
        assert session["chatterbox_server"] == B
        # Its voice is checked on the server it speaks with now.
        assert client.patch(f"/api/sessions/{sid}", json={"voice": "Beta.wav"}).status_code == 422
        assert client.patch(f"/api/sessions/{sid}", json={"voice": "Alpha.wav"}).status_code == 200
        copy = client.post("/api/sessions", json={"copy_from": sid}).json()
    assert copy["chatterbox_server"] == A


def test_a_server_picked_mid_call_goes_to_the_call_with_the_voice(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})
        client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": B})  # the same again
        client.patch(f"/api/sessions/{sid}", json={"voice": "Shared.wav"})
        client.patch(f"/api/sessions/{sid}", json={"chatterbox_server": A})
    assert bot.settings_changes == [
        {"chatterbox_server": B, "voice": "Beta.wav"},  # the same again: nothing
        {"voice": "Shared.wav"},
        {"chatterbox_server": A},  # it has the voice
    ]


# -- storage --


def test_a_session_stores_its_chatterbox_server(tmp_path):
    async def run() -> None:
        store = Storage(tmp_path / "voicedm.db")
        try:
            session = await store.create_session("m", "v", "p", chatterbox_server=A)
            assert session["chatterbox_server"] == A
            assert (await store.create_session("m", "v", "p"))["chatterbox_server"] is None
            moved = await store.update_session(session["id"], voice="w", chatterbox_server=B)
            assert (moved["voice"], moved["chatterbox_server"]) == ("w", B)
        finally:
            store.close()

    asyncio.run(run())


def test_older_sessions_have_no_chatterbox_server(tmp_path):
    path = tmp_path / "voicedm.db"
    conn = sqlite3.connect(path)
    for number, migration in enumerate(MIGRATIONS[:-1], start=1):
        conn.executescript(f"BEGIN; {migration}; PRAGMA user_version = {number}; COMMIT;")
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('2026-01-01', '2026-01-01', 'm', 'Alpha.wav', 'p')"
    )
    conn.commit()
    conn.close()

    async def run() -> dict:
        store = Storage(path)
        try:
            return await store.get_session(1)
        finally:
            store.close()

    session = asyncio.run(run())
    assert (session["voice"], session["chatterbox_server"]) == ("Alpha.wav", None)


# -- the upstream client --


def upstreams(handler=voice_servers) -> Upstreams:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Upstreams(CONFIG.ollama_servers, CONFIG.chatterbox_servers, client)


def test_the_voice_server_of_a_session():
    ups = upstreams()
    assert ups.voice_server(None) == A
    assert ups.voice_server(B) == B
    assert ups.voice_server("removed.test:8004") == A
    assert ups.chatterbox_url(B) == f"http://{B}"  # without the trailing slash
    assert ups.voice_service(B) == f"the voice server (Chatterbox) at {B}"
    single = Upstreams(CONFIG.ollama_servers, {"tts.test": "http://tts.test"}, None)
    assert single.voice_service("tts.test") == "the voice server (Chatterbox)"


def test_a_warm_up_goes_to_the_server_asked_and_names_it_when_it_fails():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers.get("connection")))
        if request.url.path == "/v1/audio/speech" and request.url.host != "tts-down.test":
            return httpx.Response(200, content=wav())
        return voice_servers(request)

    async def run() -> tuple:
        ups = upstreams(handler)
        return await ups.warm_up_voice("Beta.wav", B), await ups.warm_up_voice("x", DOWN)

    fine, down = asyncio.run(run())
    assert fine is None
    assert down == f"Cannot reach the voice server (Chatterbox) at {DOWN}."
    assert seen == [("tts-b.test", "close"), ("tts-down.test", "close")]


# -- the call --


def wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\0\0" * 240)
    return buffer.getvalue()


def test_the_server_goes_to_the_tts_service_with_the_voice_in_one_update():
    frames = settings_frames(
        {
            "voice": "Beta.wav",
            "chatterbox_server": B,
            "chatterbox_url": f"http://{B}",
            "chatterbox_service": f"the voice server (Chatterbox) at {B}",
        }
    )
    (frame,) = frames
    assert isinstance(frame, TTSUpdateSettingsFrame)
    assert frame.delta.given_fields() == {
        "voice": "Beta.wav",
        "base_url": f"http://{B}",
        "service": f"the voice server (Chatterbox) at {B}",
    }
    (voice,) = settings_frames({"voice": "Alpha.wav"})
    assert voice.delta.given_fields() == {"voice": "Alpha.wav"}


def test_the_tts_service_speaks_with_the_server_it_is_moved_to():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "tts-down.test":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=wav())

    async def run() -> list:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tts = ChatterboxTTSService(base_url=f"http://{A}/", voice="Alpha.wav", client=client)
            await tts.synthesize("Before.")
            delta = ChatterboxTTSService.Settings(
                voice="Beta.wav",
                base_url=f"http://{B}",
                service=f"the voice server (Chatterbox) at {B}",
            )
            await tts._update_settings(delta)
            await tts.synthesize("After.")
            await tts._update_settings(
                ChatterboxTTSService.Settings(
                    base_url=f"http://{DOWN}", service=f"the voice server (Chatterbox) at {DOWN}"
                )
            )
            return [frame async for frame in tts.run_tts("Down.", "ctx")]

    failed = asyncio.run(run())
    sent = [(r.url.host, r.url.path, json.loads(r.content)["voice"]) for r in requests]
    assert sent == [
        ("tts-a.test", "/v1/audio/speech", "Alpha.wav"),
        ("tts-b.test", "/v1/audio/speech", "Beta.wav"),
        ("tts-down.test", "/v1/audio/speech", "Beta.wav"),
    ]
    (error,) = failed
    assert error.error == f"Cannot reach the voice server (Chatterbox) at {DOWN}."


def test_a_call_whose_speech_stopped_names_the_server_it_ended_on():
    async def run() -> list[str]:
        async with httpx.AsyncClient() as client:
            service = f"the voice server (Chatterbox) at {B}"
            tts = ChatterboxTTSService(
                base_url=f"http://{B}", service=service, voice="Beta.wav", client=client
            )
            gave_up: list[str] = []
            errors = ErrorReporter(None, tts, lambda s, m: None, gave_up.append)

            tts.failures_in_a_row = 3
            errors.handle(ErrorFrame(error="Cannot reach it.", processor=tts))
            return gave_up

    assert asyncio.run(run()) == [
        f"Speech has stopped working, so the call was ended. Check the voice server "
        f"(Chatterbox) at {B} and call again."
    ]
    assert tts_gave_up() == (
        "Speech has stopped working, so the call was ended. Check the voice server "
        "(Chatterbox) and call again."
    )
