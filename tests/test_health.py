import asyncio

import httpx
from fakes import FakeBot
from fastapi.testclient import TestClient

from voicedm import upstream
from voicedm.app import create_app
from voicedm.config import Config

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_url="http://tts.test")


def client_for(handler) -> TestClient:
    return TestClient(create_app(CONFIG, transport=httpx.MockTransport(handler), bot=FakeBot()))


def get_health(handler) -> dict:
    """The health with the voice server checked too (the page never asks for that)."""
    with client_for(handler) as client:
        response = client.get("/api/health", params={"chatterbox": "true"})
    assert response.status_code == 200
    return response.json()


def test_both_upstreams_up():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/v1/audio/voices":
            return httpx.Response(200, json={"voices": []})
        return httpx.Response(404)

    body = get_health(handler)
    assert body == {
        "status": "ok",
        "upstreams": {"ollama": True, "chatterbox": True},
        "ollama_servers": {"ollama.test": True},
        "llm_servers": {"ollama.test": True},
        "openrouter_key": False,
        "call": None,
        "stt_engines": ["whisper", "parakeet"],
    }
    assert sorted(seen) == ["http://ollama.test/api/tags", "http://tts.test/v1/audio/voices"]


def test_the_voice_server_is_only_checked_when_asked():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        return httpx.Response(200, json={"models": []})

    with client_for(handler) as client:
        body = client.get("/api/health").json()
    assert body["upstreams"] == {"ollama": True, "chatterbox": None}
    assert seen == ["ollama.test"]


def test_unreachable_upstreams_reported_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    body = get_health(handler)
    assert body == {
        "status": "ok",
        "upstreams": {"ollama": False, "chatterbox": False},
        "ollama_servers": {"ollama.test": False},
        "llm_servers": {"ollama.test": False},
        "openrouter_key": False,
        "call": None,
        "stt_engines": ["whisper", "parakeet"],
    }


def test_error_status_reported_down():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ollama.test":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(503)

    body = get_health(handler)
    assert body["upstreams"] == {"ollama": True, "chatterbox": False}


def test_slow_upstream_times_out(monkeypatch):
    monkeypatch.setattr(upstream, "HEALTH_TIMEOUT", 0.1)

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "tts.test":
            await asyncio.sleep(10)
        return httpx.Response(200, json={})

    async def check() -> dict[str, bool]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ups = upstream.Upstreams(CONFIG.ollama_servers, CONFIG.chatterbox_url, client)
            upstreams, _ = await asyncio.wait_for(ups.health(chatterbox=True), timeout=2)
            return upstreams

    assert asyncio.run(check()) == {"ollama": True, "chatterbox": False}


def test_ollama_is_up_while_any_server_answers():
    config = Config(
        ollama_urls=("http://gpu.test:11434", "http://cpu.test:11434"),
        chatterbox_url="http://tts.test",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gpu.test":
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, json={})

    app = create_app(config, transport=httpx.MockTransport(handler), bot=FakeBot())
    with TestClient(app) as client:
        body = client.get("/api/health").json()
    assert body["upstreams"] == {"ollama": True, "chatterbox": None}
    assert body["ollama_servers"] == {"gpu.test:11434": False, "cpu.test:11434": True}


def test_index_page_served():
    with client_for(lambda request: httpx.Response(200)) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "voicedm" in response.text
