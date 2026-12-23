"""voicedm keeps no connection open to the voice server, and asks it nothing by itself.

A voice server can be started on demand and stopped after a while without
connections (by a socket proxy). An idle kept-alive connection, or a request the page
sends every half minute, would keep it running for good. These tests use a real
server on a local port that keeps every connection open for as long as the client
does, as a server without a keep-alive timeout would, and count what is open.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import wave
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from fakes import FakeBot
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import Config
from voicedm.tts_chatterbox import ChatterboxTTSService
from voicedm.upstream import Upstreams


def short_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(bytes(4800))
    return buffer.getvalue()


class VoiceServer(ThreadingHTTPServer):
    """A fake voice server that keeps connections alive (HTTP/1.1) until the client
    closes them or asks it to; ``open`` is the number of connections open now."""

    daemon_threads = True

    def __init__(self) -> None:
        self.open = 0
        self.requests: list[str] = []
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), VoiceHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def wait_closed(self, timeout: float = 2.0) -> int:
        """Connections still open once they had ``timeout`` seconds to close."""
        deadline = time.monotonic() + timeout
        while self.open and time.monotonic() < deadline:
            time.sleep(0.02)
        return self.open


class VoiceHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: VoiceServer

    def setup(self) -> None:
        super().setup()
        with self.server.lock:
            self.server.open += 1

    def finish(self) -> None:
        super().finish()
        with self.server.lock:
            self.server.open -= 1

    def log_message(self, *args) -> None:
        pass

    def reply(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.requests.append(f"GET {self.path}")
        self.reply(json.dumps({"voices": ["Alpha.wav"]}).encode(), "application/json")

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.requests.append(f"POST {self.path}")
        self.reply(short_wav(), "audio/wav")


@pytest.fixture
def voice_server() -> Iterator[VoiceServer]:
    server = VoiceServer()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


async def test_the_server_keeps_connections_open_unless_asked(voice_server):
    """The fake is a fair test: a client that keeps connections alive keeps one open."""
    async with httpx.AsyncClient() as client:
        await client.get(f"{voice_server.url}/v1/audio/voices")
        await asyncio.sleep(0.3)
        assert voice_server.open == 1
    assert voice_server.wait_closed() == 0  # closed with the client


async def test_requests_to_the_voice_server_leave_no_connection_open(voice_server):
    async with httpx.AsyncClient() as client:
        upstreams = Upstreams(
            {"ollama.test": "http://ollama.test"}, {"tts.test": voice_server.url}, client
        )
        assert await upstreams.list_voices() == ["Alpha.wav"]
        assert voice_server.wait_closed() == 0
        assert await upstreams.check_voice("Alpha.wav") is None
        assert voice_server.wait_closed() == 0
        assert await upstreams.chatterbox_ok()
        assert voice_server.wait_closed() == 0
        assert await upstreams.warm_up_voice("Alpha.wav") is None
        assert voice_server.wait_closed() == 0
    assert len(voice_server.requests) == 4


async def test_each_sentence_of_a_call_leaves_no_connection_open(voice_server):
    async with httpx.AsyncClient() as client:
        tts = ChatterboxTTSService(base_url=voice_server.url, voice="Alpha.wav", client=client)
        for text in ("One sentence.", "Another one."):
            audio = await tts.synthesize(text)
            assert audio.sample_rate == 24000
            assert voice_server.wait_closed() == 0
    assert voice_server.requests == ["POST /v1/audio/speech"] * 2


def test_the_health_check_does_not_ask_the_voice_server(voice_server):
    """The page polls the health while it is open; that must not reach the voice
    server. Asking for it explicitly does, and leaves nothing open."""
    ollama = httpx.MockTransport(lambda request: httpx.Response(200, json={"models": []}))

    class Ollama(httpx.AsyncBaseTransport):
        """Fakes Ollama; everything else goes to the network."""

        def __init__(self) -> None:
            self.network = httpx.AsyncHTTPTransport()

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.host == "ollama.test":
                return await ollama.handle_async_request(request)
            return await self.network.handle_async_request(request)

        async def aclose(self) -> None:
            await self.network.aclose()

    config = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=(voice_server.url,))
    with TestClient(create_app(config, transport=Ollama(), bot=FakeBot())) as page:
        for _ in range(5):
            health = page.get("/api/health").json()
            assert health["upstreams"] == {"ollama": True, "chatterbox": None}
        assert voice_server.requests == []
        asked = page.get("/api/health", params={"chatterbox": "true"}).json()
        assert asked["upstreams"] == {"ollama": True, "chatterbox": True}
        assert voice_server.requests == ["GET /v1/audio/voices"]
        assert voice_server.wait_closed() == 0
