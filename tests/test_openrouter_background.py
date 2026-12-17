"""voicedm asks OpenRouter nothing by itself: not at startup, not when the page polls
the health or lists the models and sessions, not on a timer; only when a person
asks (the key checked, the catalogue opened) or a call runs.

As in ``test_voice_connections.py``, OpenRouter is a real server on a local port
(``VOICEDM_OPENROUTER_URL`` points there), which counts every request it gets, and a
key is stored before voicedm starts, so OpenRouter is offered throughout.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fakes import OPENROUTER_KEY, OPENROUTER_MODELS, PLAIN, FakeBot, fake_upstreams
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import Config, Secret
from voicedm.openrouter import KeyFile


class OpenRouterStandIn(ThreadingHTTPServer):
    """Answers the model list and the key's status, and counts every request."""

    daemon_threads = True

    def __init__(self) -> None:
        self.requests: list[str] = []
        super().__init__(("127.0.0.1", 0), StandInHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/api/v1"


class StandInHandler(BaseHTTPRequestHandler):
    server: OpenRouterStandIn

    def log_message(self, *args) -> None:
        pass

    def do_GET(self) -> None:
        self.server.requests.append(f"GET {self.path}")
        if self.path.endswith("/models"):
            body = OPENROUTER_MODELS
        else:
            body = {"data": {"limit": None, "limit_remaining": None, "usage": 0}}
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        self.server.requests.append(f"POST {self.path}")
        self.send_response(500)
        self.end_headers()


@pytest.fixture
def openrouter() -> Iterator[OpenRouterStandIn]:
    server = OpenRouterStandIn()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


class FakeUpstreams(httpx.AsyncBaseTransport):
    """Fakes Ollama and the voice server; everything else goes to the network (the
    local OpenRouter)."""

    def __init__(self) -> None:
        self.network = httpx.AsyncHTTPTransport()
        self.fake = httpx.MockTransport(fake_upstreams)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host in ("ollama.test", "tts.test"):
            return await self.fake.handle_async_request(request)
        return await self.network.handle_async_request(request)

    async def aclose(self) -> None:
        await self.network.aclose()


def page_for(tmp_path: Path, openrouter: OpenRouterStandIn) -> TestClient:
    data = tmp_path / "data"
    KeyFile.in_dir(data).store(Secret(OPENROUTER_KEY))  # pasted in some time before
    config = Config(
        ollama_urls=("http://ollama.test",),
        chatterbox_url="http://tts.test",
        data_dir=data,
        openrouter_url=openrouter.url,
        openrouter_models=(PLAIN,),
    )
    return TestClient(create_app(config, transport=FakeUpstreams(), bot=FakeBot()))


def test_the_stand_in_is_a_fair_test(openrouter):
    """A request voicedm makes does reach it."""
    assert httpx.get(f"{openrouter.url}/models").json() == OPENROUTER_MODELS
    assert openrouter.requests == ["GET /api/v1/models"]


def test_nothing_goes_to_openrouter_unless_a_person_asks(tmp_path, openrouter):
    with page_for(tmp_path, openrouter) as page:
        # What an open page does by itself, again and again, and a person working
        # with sessions and settings that do not need OpenRouter.
        for _ in range(3):
            health = page.get("/api/health").json()
            assert health["llm_servers"] == {"ollama.test": True, "openrouter": True}
            assert [m["server"] for m in page.get("/api/models").json()] == [
                "ollama.test",
                "openrouter",
            ]
            page.get("/api/sessions")
            page.get("/api/openrouter/key")
            page.get("/api/openrouter/saved")
            page.get("/api/memory")
        session = page.post("/api/sessions").json()
        sid = session["id"]
        moved = page.patch(
            f"/api/sessions/{sid}", json={"model": PLAIN, "llm_server": "openrouter"}
        )
        assert moved.status_code == 200, moved.text
        page.patch(f"/api/sessions/{sid}", json={"fast_provider": False, "system_prompt": "Hi"})
        page.get(f"/api/sessions/{sid}")
        page.post("/api/models/unload")
        time.sleep(0.5)  # anything started in the background has had time to run
        assert openrouter.requests == []

        # A person asking reaches it, once each.
        assert page.get("/api/openrouter/key?check=true").json()["check"]["checked"] is True
        assert openrouter.requests == ["GET /api/v1/key"]
        assert page.get("/api/openrouter/catalogue").status_code == 200
        assert openrouter.requests == ["GET /api/v1/key", "GET /api/v1/models"]
        page.get("/api/health")
        page.get("/api/models")
        assert len(openrouter.requests) == 2
    # Nor on the way down.
    assert len(openrouter.requests) == 2


def test_a_restart_with_a_key_asks_openrouter_nothing(tmp_path, openrouter):
    with page_for(tmp_path, openrouter) as page:
        page.get("/api/health")
    with page_for(tmp_path, openrouter) as page:
        assert page.get("/api/openrouter/key").json()["set"] is True
    assert openrouter.requests == []
