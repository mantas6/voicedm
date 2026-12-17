"""Test doubles shared by the test modules."""

import asyncio
import json
from pathlib import Path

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
        self.ended: list[tuple[str, str | None, bool]] = []
        self.fail = fail  # raised when a call starts, as a broken pipeline would
        self.crash = asyncio.Event()  # set to make the running call fail
        self.reasoned: set[tuple[str | None, str]] = set()  # models seen reasoning

    async def load(self) -> None:
        self.loaded = True

    async def run(self, connection, upstreams, store, call) -> None:
        self.calls.append((connection.pc_id, call.session_id))
        if self.fail:
            raise self.fail
        done = asyncio.Event()

        async def apply(changes: dict[str, str]) -> None:
            self.settings_changes.append(changes)

        async def end(reason: str, message: str | None, retry: bool) -> None:
            self.ended.append((reason, message, retry))
            done.set()

        async def typed(text: str) -> None:
            self.typed.append(text)

        await call.attach(apply, end, typed)
        try:
            crash = asyncio.create_task(self.crash.wait())
            finished = asyncio.create_task(done.wait())
            await asyncio.wait({crash, finished}, return_when=asyncio.FIRST_COMPLETED)
            crash.cancel()
            finished.cancel()
            if self.crash.is_set():
                raise RuntimeError("the pipeline crashed")
        finally:
            call.detach()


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


# -- OpenRouter --

# A sample of OpenRouter's public model list (``GET /api/v1/models``), recorded in
# December 2026 and cut to a dozen models that show each case: a model that does not
# reason, ones with effort levels (with ``none``, without it and always reasoning,
# reasoning only when asked), one that reasons without levels, one that always
# reasons without levels, a free one, an alias (``~``), a batch-only one, a router
# with variable prices and one with ``persistent``. Descriptions are shortened.
OPENROUTER_MODELS = json.loads((Path(__file__).parent / "openrouter_models.json").read_text())
OPENROUTER_KEY = "sk-or-v1-0123456789abcdef-test-key-never-shown"
PLAIN = "juice/juice-1"  # does not reason
LEVELS = "deepseek/deepseek-v4.1-flash-1214"  # max, high, low, none; on by default
MANDATORY = "meta/muse-ember-1.1"  # always reasons, max to minimal
ON_ONLY = "xiaomi/mimo-v2.6-flash-mopd"  # reasons without levels
OFF_BY_DEFAULT = "upstage/solar-mini-4-5"  # every level, off unless asked
MANDATORY_NO_LEVELS = "~recursive/flint-latest:free"
FREE = "scaledown/toolcall-fast:free"
BATCH = "deepseek/deepseek-v4.1-flash-1214:batch"
ROUTER = "openrouter/auto"
MUSIC = "google/lyria-4"  # free, and writes audio as well as text
PROMPT_TOKENS_OR = 120
COST = 0.00042


def sse(data: dict | str) -> bytes:
    """One server-sent event."""
    text = data if isinstance(data, str) else json.dumps(data)
    return f"data: {text}\n\n".encode()


def chunk(model: str, delta: dict, finish: str | None = None, **extra) -> dict:
    """A ``chat.completion.chunk`` as OpenRouter streams it."""
    return {
        "id": "gen-1797000000-test",
        "provider": "TestProvider",
        "model": model,
        "object": "chat.completion.chunk",
        "created": 1797000000,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", **delta},
                "finish_reason": finish,
                "native_finish_reason": finish,
            }
        ],
        **extra,
    }


def usage(reasoning_tokens: int = 0) -> dict:
    """The usage OpenRouter sends with every reply, unasked."""
    return {
        "prompt_tokens": PROMPT_TOKENS_OR,
        "completion_tokens": 7 + reasoning_tokens,
        "total_tokens": PROMPT_TOKENS_OR + 7 + reasoning_tokens,
        "cost": COST,
        "is_byok": False,
        "prompt_tokens_details": {
            "cached_tokens": 100,
            "cache_write_tokens": 0,
            "audio_tokens": 0,
            "video_tokens": 0,
        },
        "cost_details": {
            "upstream_inference_cost": None,
            "upstream_inference_prompt_cost": 0.0003,
            "upstream_inference_completions_cost": 0.00012,
        },
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens, "image_tokens": 0},
    }


def or_error(status: int, message: str, extra: dict | None = None, **metadata) -> httpx.Response:
    """An OpenRouter error answer: ``{"error": {"message", "code", "metadata"}}``
    with the HTTP status as its code, and ``extra`` beside ``error``."""
    body: dict = {"error": {"message": message, "code": status}, **(extra or {})}
    if metadata:
        body["error"]["metadata"] = metadata
    return httpx.Response(status, json=body)


# The errors seen from OpenRouter itself.
WRONG_KEY = "User not found."
NO_KEY = "No cookie auth credentials found"
MANDATORY_REASONING = "Reasoning is mandatory for this endpoint and cannot be disabled."


def data_policy_refusal() -> httpx.Response:
    """No provider of the model takes requests with ``data_collection: "deny"``."""
    return or_error(
        404,
        "No endpoints found matching your data policy (Free model training). Configure: "
        "https://openrouter.ai/settings/privacy",
        routing_funnel=[{"step": "Initial Endpoints", "endpoint_count": 1}],
        failed_routing_step="Filter by Data Policy",
    )


def unknown_model(model: str) -> httpx.Response:
    """A model id OpenRouter does not know; the answer names the account."""
    return or_error(
        400, f"{model} is not a valid model ID", {"user_id": "user_0123456789TESTUSERID"}
    )


class StreamedReply(httpx.AsyncByteStream):
    """One streamed answer: text chunks; ``("reasoning", text)`` for reasoning; an
    ``asyncio.Event`` holds the answer there until set; an exception becomes an
    error chunk in the stream (HTTP 200 stays); ``"cut"`` ends the stream there, as
    a dropped connection does; ``":"`` sends a comment line, as OpenRouter may while
    a model starts. As OpenRouter, it repeats reasoning in ``reasoning_details``,
    sends ``"reasoning": null`` in the first chunk of text after it, and ends a
    reply with two chunks: one with ``finish_reason`` and one more with the usage.
    Notes whether the client closed it before the end."""

    def __init__(self, model: str, chunks: list, *, done: bool = True) -> None:
        self.model = model
        self.chunks = chunks
        self.done = done
        self.finished = False
        self.closed_early = False

    async def __aiter__(self):
        reasoned = 0
        reasoning = False
        for item in self.chunks:
            if isinstance(item, asyncio.Event):
                await item.wait()
            elif isinstance(item, Exception):
                error = {
                    "code": 502,
                    "message": str(item),
                    "metadata": {"error_type": "provider_unavailable"},
                }
                yield sse(chunk(self.model, {"content": ""}, "error", error=error))
                self.finished = True
                return
            elif item == "cut":
                self.finished = True
                return
            elif item == ":":
                yield b": OPENROUTER PROCESSING\n\n"
            elif isinstance(item, tuple):
                reasoned += len(item[1].split())
                reasoning = True
                details = [
                    {"type": "reasoning.text", "text": item[1], "format": "unknown", "index": 0}
                ]
                delta = {"content": "", "reasoning": item[1], "reasoning_details": details}
                yield sse(chunk(self.model, delta))
            else:
                delta = {"content": item}
                if reasoning:
                    delta["reasoning"] = None
                    reasoning = False
                yield sse(chunk(self.model, delta))
        yield sse(chunk(self.model, {"content": ""}, "stop"))
        yield sse(
            chunk(self.model, {"content": ""}, "stop", service_tier=None, usage=usage(reasoned))
        )
        if self.done:
            yield sse("[DONE]")
        self.finished = True

    async def aclose(self) -> None:
        self.closed_early = not self.finished


class FakeOpenRouter:
    """OpenRouter's API as voicedm uses it, speaking its wire format: the public
    model list (``models``, the recorded sample unless replaced), the key's status,
    and chat completions, streamed as server-sent events
    or not. Each chat request takes the next of ``replies``: a list for
    ``StreamedReply`` (or the text of an answer that is not streamed), or a whole
    ``httpx.Response`` such as an error.

    Every request is recorded in ``requests`` (method, path, whether it carried the
    key, and the body); one without the right key (``key``, which a test stores
    through ``PUT /api/openrouter/key``) is refused as OpenRouter refuses it. A chat
    request that turns off reasoning on a model whose reasoning is mandatory is
    refused as OpenRouter refuses it, without taking a reply. Any other reasoning
    setting is taken, as OpenRouter takes a level a model does not list."""

    def __init__(self, replies: list | None = None, models: dict | None = None) -> None:
        self.replies = list(replies or [])
        self.models = OPENROUTER_MODELS if models is None else models
        self.requests: list[dict] = []
        self.streams: list[StreamedReply] = []
        self.key = OPENROUTER_KEY
        # As a real key's answer, with its label, a masked form of the key.
        self.key_data = {
            "label": "sk-or-v1-012...own",
            "limit": 20,
            "limit_remaining": 17.5,
            "limit_reset": "monthly",
            "usage": 2.5,
            "usage_daily": 0.25,
            "usage_weekly": 1.0,
            "usage_monthly": 2.5,
            "is_free_tier": False,
            "is_management_key": False,
            "expires_at": "2027-06-30T00:00:00Z",
            "rate_limit": {"requests": -1, "interval": "10s"},
        }
        self.key_answer: httpx.Response | None = None  # instead of key_data
        self.down = False

    def mandatory(self, model: str) -> bool:
        for entry in self.models.get("data", []):
            if entry.get("id") == model:
                return bool((entry.get("reasoning") or {}).get("mandatory"))
        return False

    @property
    def chats(self) -> list[dict]:
        return [r["body"] for r in self.requests if r["path"].endswith("/chat/completions")]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        authorised = request.headers.get("authorization") == f"Bearer {self.key}"
        body = json.loads(request.content) if request.content else None
        self.requests.append(
            {"method": request.method, "path": path, "key": authorised, "body": body}
        )
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        if path.endswith("/models"):
            return httpx.Response(200, json=self.models)
        if not request.headers.get("authorization"):
            return or_error(401, NO_KEY)
        if not authorised:
            return or_error(401, WRONG_KEY)
        if path.endswith("/key"):
            return self.key_answer or httpx.Response(200, json={"data": self.key_data})
        if not path.endswith("/chat/completions"):
            return or_error(404, "Not Found")
        if self.mandatory(body["model"]) and body.get("reasoning") in (
            {"enabled": False},
            {"effort": "none"},
        ):
            return or_error(400, MANDATORY_REASONING, provider_name=None)
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if not body.get("stream"):
            text = (
                reply if isinstance(reply, str) else "".join(c for c in reply if isinstance(c, str))
            )
            return httpx.Response(
                200,
                json={
                    "id": "gen-1797000000-test",
                    "provider": "TestProvider",
                    "model": body["model"],
                    "object": "chat.completion",
                    "created": 1797000000,
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "native_finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": text,
                                "refusal": None,
                                "reasoning": None,
                            },
                        }
                    ],
                    "usage": usage(),
                },
            )
        stream = StreamedReply(body["model"], reply)
        self.streams.append(stream)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
