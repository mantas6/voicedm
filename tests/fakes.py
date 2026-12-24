"""Test doubles shared by the test modules."""

import asyncio

import httpx
from aiortc import RTCConfiguration, RTCPeerConnection


class FakeBot:
    """Stands in for the pipeline: records calls and their settings changes, and stays
    'in a call' until cancelled."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.loaded = False
        self.calls: list[tuple[str, int]] = []
        self.settings_changes: list[dict[str, str]] = []
        self.typed: list[str] = []  # messages typed during its calls
        self.kinds: list[str | None] = []  # the kind of each (a photo's description)
        self.shown: list[str | None] = []  # the text shown and stored for each, if given
        self.ended: list[tuple[str, str | None, bool]] = []
        self.fail = fail  # raised when a call starts, as a broken pipeline would
        self.crash = asyncio.Event()  # set to make the running call fail
        self.reasoned: set[tuple[str | None, str]] = set()  # models seen reasoning
        self.setup = 0.0  # seconds a call takes to be set up before it can be ended cleanly
        self.ending: float | None = 0.0  # seconds a call takes to end once asked; None: never
        self.stubborn: asyncio.Event | None = None  # if given, a call ignores cancelling until set
        self.running = 0  # calls running now
        self.most_running = 0  # the most calls that ever ran at once
        self.think_dropped: dict = {}  # think values left out for a model
        # What its calls answer "Compact now" with, one by one (None: started); asked
        # once the list is empty, they answer that it started.
        self.compacts: list[str | None] = []
        self.compacted = 0  # how often its calls were asked to compact
        self.chat_end = None  # handed on as the chat a call ended with, if set
        # The context size (tokens) its calls say they send, as the bot resolves it;
        # None leaves it unset. ``active`` is the call running, if any.
        self.context_tokens: int | None = None
        self.active = None

    async def load(self) -> None:
        self.loaded = True

    async def run(self, connection, upstreams, store, call) -> None:
        self.calls.append((connection.pc_id, call.session_id))
        self.running += 1
        self.most_running = max(self.most_running, self.running)
        try:
            await self._run(call)
        except asyncio.CancelledError:
            if self.stubborn is None:
                raise
            await self.stubborn.wait()
        finally:
            self.running -= 1

    async def _run(self, call) -> None:
        if self.fail:
            raise self.fail
        await asyncio.sleep(self.setup)
        done = asyncio.Event()

        async def apply(changes: dict[str, str]) -> None:
            self.settings_changes.append(changes)

        async def end(reason: str, message: str | None, retry: bool) -> None:
            self.ended.append((reason, message, retry))
            if self.ending is not None:
                asyncio.get_running_loop().call_later(self.ending, done.set)

        async def typed(text: str, kind: str | None = None, shown: str | None = None) -> None:
            self.typed.append(text)
            self.kinds.append(kind)
            self.shown.append(shown)

        async def compact() -> str | None:
            self.compacted += 1
            return self.compacts.pop(0) if self.compacts else None

        if self.context_tokens is not None:
            call.context_tokens = self.context_tokens
        self.active = call
        await call.attach(apply, end, typed, compact=compact)
        try:
            crash = asyncio.create_task(self.crash.wait())
            finished = asyncio.create_task(done.wait())
            try:
                await asyncio.wait({crash, finished}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                crash.cancel()
                finished.cancel()
            if self.crash.is_set():
                raise RuntimeError("the pipeline crashed")
        finally:
            call.detach()
            if self.chat_end is not None:
                call.chat_ended(self.chat_end)


TAGS = {"models": [{"name": "first-model:latest"}, {"name": "second-model:7b"}]}
VOICES = {"voices": ["Alpha.wav", "Beta.wav"]}


def fake_upstreams(request: httpx.Request) -> httpx.Response:
    """Ollama and Chatterbox listing endpoints with two models and two voices."""
    if request.url.path == "/api/tags":
        return httpx.Response(200, json=TAGS)
    if request.url.path == "/v1/audio/voices":
        return httpx.Response(200, json=VOICES)
    return httpx.Response(404)


async def make_offer_async() -> dict:
    """A real browser-like SDP offer (audio + data channel), host candidates only."""
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    pc.addTransceiver("audio", direction="sendrecv")
    pc.createDataChannel("messages")
    await pc.setLocalDescription(await pc.createOffer())
    description = {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    await pc.close()
    return description


def make_offer() -> dict:
    return asyncio.run(make_offer_async())
