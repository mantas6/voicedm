import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from voicedm import upstream
from voicedm.upstream import (
    HEALTH,
    LOADED_CONTEXT,
    MEMORY,
    OLLAMA,
    UNLOAD,
    WARM_UP,
    ChatPiece,
    LLMBackend,
    OllamaBackend,
    UpstreamError,
    Upstreams,
    Usage,
    explain,
)

TAGS = {"models": [{"name": "first-model:latest"}, {"name": "second-model:7b"}]}
VOICES = {"status": "ok", "voices": ["Alpha.wav", "Beta.wav"]}


ONE = {"ollama.test": "http://ollama.test"}
# Three Ollama servers: two with models, and one that is down.
THREE = {
    "gpu.test:11434": "http://gpu.test:11434",
    "cpu.test:11434": "http://cpu.test:11434",
    "down.test:11434": "http://down.test:11434",
}
GPU_TAGS = {"models": [{"name": "big:70b"}, {"name": "shared:8b"}]}
CPU_TAGS = {"models": [{"name": "shared:8b"}, {"name": "small:1b"}]}


def make(
    handler, tts_timeout: float = 5.0, servers: dict[str, str] = ONE
) -> tuple[Upstreams, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Upstreams(servers, "http://tts.test", client, tts_timeout), client


def three_servers(request: httpx.Request) -> httpx.Response:
    """The servers of ``THREE``: tags, nothing loaded and a model check on each,
    nothing at down.test."""
    tags = {"gpu.test": GPU_TAGS, "cpu.test": CPU_TAGS}.get(request.url.host)
    if tags is None:
        raise httpx.ConnectError("connection refused", request=request)
    if request.url.path == "/api/tags":
        return httpx.Response(200, json=tags)
    if request.url.path == "/api/ps":
        return httpx.Response(200, json={"models": []})
    names = [m["name"] for m in tags["models"]]
    if json.loads(request.content)["model"] not in names:
        return httpx.Response(404, json={"error": "model not found"})
    if request.url.path == "/api/chat":
        reply = {"message": {"role": "assistant", "content": f"from {request.url.host}"}}
        return httpx.Response(200, json=reply)
    return httpx.Response(200, json={"done": True})


def fake_upstreams(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/tags":
        return httpx.Response(200, json=TAGS)
    if request.url.path == "/v1/audio/voices":
        return httpx.Response(200, json=VOICES)
    return httpx.Response(404)


async def test_list_models_and_voices():
    ups, client = make(fake_upstreams)
    async with client:
        assert await ups.list_models() == ["first-model:latest", "second-model:7b"]
        assert await ups.list_voices() == ["Alpha.wav", "Beta.wav"]


async def test_resolve_prefers_configured_values_without_asking():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    ups, client = make(handler)
    async with client:
        assert await ups.resolve_model("my-model") == ("my-model", "ollama.test")
        assert await ups.resolve_voice("my-voice.wav") == "my-voice.wav"


async def test_resolve_falls_back_to_first_listed():
    ups, client = make(fake_upstreams)
    async with client:
        assert await ups.resolve_model(None) == ("first-model:latest", "ollama.test")
        assert await ups.resolve_voice(None) == "Alpha.wav"


async def test_resolve_model_finds_the_configured_default_on_its_server():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        assert await ups.resolve_model("small:1b") == ("small:1b", "cpu.test:11434")
        assert await ups.resolve_model("shared:8b") == ("shared:8b", "gpu.test:11434")
        # A default that no server has is still the default; its server is found
        # when it is used.
        assert await ups.resolve_model("gone:1b") == ("gone:1b", None)
        # Without a default: the first model of the first server.
        assert await ups.resolve_model(None) == ("big:70b", "gpu.test:11434")


async def test_resolve_model_skips_servers_that_are_down():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "gpu.test":
            raise httpx.ConnectError("connection refused", request=request)
        return three_servers(request)

    ups, client = make(handler, servers=THREE)
    async with client:
        assert await ups.resolve_model(None) == ("shared:8b", "cpu.test:11434")


async def test_resolve_model_with_every_server_down():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    ups, client = make(handler, servers=THREE)
    async with client:
        # A configured default is taken as it is; its server is found when it is used.
        assert await ups.resolve_model("my-model") == ("my-model", None)
        with pytest.raises(UpstreamError) as failure:
            await ups.resolve_model(None)
    assert failure.value.kind == "unreachable"


async def test_resolve_with_nothing_installed_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [], "voices": []})

    ups, client = make(handler)
    async with client:
        with pytest.raises(UpstreamError, match="no models"):
            await ups.resolve_model(None)
        with pytest.raises(UpstreamError, match="no voices"):
            await ups.resolve_voice(None)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, text="boom"),
        httpx.Response(200, json={"unexpected": True}),
        httpx.Response(200, text="not json", headers={"content-type": "application/json"}),
    ],
)
async def test_listing_errors_raise_upstream_error(response):
    ups, client = make(lambda request: response)
    async with client:
        with pytest.raises(UpstreamError):
            await ups.list_models()
        with pytest.raises(UpstreamError):
            await ups.list_voices()


async def test_listing_unreachable_raises_upstream_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    ups, client = make(handler)
    async with client:
        with pytest.raises(UpstreamError, match="connection refused"):
            await ups.list_models()


async def test_warm_up_loads_model_and_synthesizes_a_word():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(200, content=b"RIFF....WAVE", headers={"content-type": "audio/wav"})

    ups, client = make(handler)
    async with client:
        assert (
            await ups.warm_up_model("some-model", None, context_size=8192, keep_alive=7200) is None
        )
        assert await ups.warm_up_voice("Beta.wav") is None
    by_path = dict(seen)
    # Loaded with the call's context size, so its turns do not reload it, and kept
    # loaded for the session's time.
    assert by_path["/api/generate"] == {
        "model": "some-model",
        "stream": False,
        "keep_alive": 7200,
        "options": {"num_ctx": 8192},
    }
    speech = by_path["/v1/audio/speech"]
    assert speech["voice"] == "Beta.wav"
    assert speech["input"]


async def test_warm_up_failures_say_which_upstream_and_why():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            return httpx.Response(404, json={"error": "model 'missing:1b' not found"})
        raise httpx.ConnectError("connection refused", request=request)

    ups, client = make(handler)
    async with client:
        ollama = await ups.warm_up_model("missing:1b", None, context_size=4096, keep_alive=300)
        chatterbox = await ups.warm_up_voice("Alpha.wav")
    assert ollama == (
        "The model “missing:1b” is not available on the language model server (Ollama). "
        "Pick another in Settings."
    )
    assert chatterbox == "Cannot reach the voice server (Chatterbox)."


async def test_warm_up_times_out(monkeypatch):
    monkeypatch.setattr(upstream, "OLLAMA_WARMUP_TIMEOUT", 0.1)

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200)

    ups, client = make(handler, tts_timeout=0.1)
    async with client:
        ollama = await asyncio.wait_for(
            ups.warm_up_model("m", None, context_size=4096, keep_alive=300), timeout=2
        )
        chatterbox = await asyncio.wait_for(ups.warm_up_voice("v"), timeout=2)
    assert ollama == "The language model server (Ollama) did not answer in time."
    assert chatterbox == "The voice server (Chatterbox) did not answer in time."


async def test_chat_returns_the_reply_text():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.path, json.loads(request.content)))
        reply = {"message": {"role": "assistant", "content": "A summary."}, "eval_count": 3}
        return httpx.Response(200, json=reply)

    ups, client = make(handler)
    async with client:
        messages = [{"role": "user", "content": "hi"}]
        reply = await ups.chat(
            "m", messages, limit=5, context_size=16384, keep_alive=-1, think=None
        )
        assert reply == "A summary."
    body = {
        "model": "m",
        "messages": messages,
        "stream": False,
        "keep_alive": -1,
        "options": {"num_ctx": 16384},
    }
    assert requests == [("/api/chat", body)]


async def test_chat_failures_raise_upstream_error():
    for response in (httpx.Response(500), httpx.Response(200, json={"error": "x"})):
        ups, client = make(lambda request, r=response: r)
        async with client:
            with pytest.raises(UpstreamError):
                await ups.chat("m", [], limit=5, context_size=4096, keep_alive=300, think=None)


def ndjson(*pieces: dict) -> bytes:
    return b"".join(json.dumps(piece).encode() + b"\n" for piece in pieces)


async def test_stream_chat_yields_each_piece_and_sends_the_context_size_and_keep_alive():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.url.host, request.url.path, json.loads(request.content)))
        body = ndjson(
            {"message": {"role": "assistant", "content": "", "thinking": "Hm."}, "done": False},
            {"message": {"role": "assistant", "content": "Hello."}, "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 2},
        )
        return httpx.Response(200, content=body, headers={"content-type": "application/x-ndjson"})

    ups, client = make(handler, servers=THREE)
    messages = [{"role": "user", "content": "hi"}]
    async with client:
        pieces = [
            p
            async for p in ups.stream_chat(
                "m", messages, "cpu.test:11434", context_size=8192, keep_alive=1800, think=None
            )
        ]
    assert [(p.text, p.reasoning) for p in pieces] == [("", "Hm."), ("Hello.", ""), ("", "")]
    assert pieces[-1].done
    assert requests == [
        (
            "cpu.test",
            "/api/chat",
            {
                "model": "m",
                "messages": messages,
                "stream": True,
                "keep_alive": 1800,
                "options": {"num_ctx": 8192},
            },
        )
    ]


@pytest.mark.parametrize(
    ("respond", "kind", "status"),
    [
        (lambda r: httpx.Response(404, json={"error": "model 'm' not found"}), "status", 404),
        (lambda r: httpx.Response(200, content=ndjson({"error": "out of memory"})), "error", None),
        (lambda r: httpx.Response(200, content=b"not json\n"), "invalid", None),
    ],
)
async def test_stream_chat_failures(respond, kind, status):
    ups, client = make(respond)
    async with client:
        with pytest.raises(UpstreamError) as failure:
            async for _ in ups.stream_chat(
                "m", [], None, context_size=4096, keep_alive=300, think=None
            ):
                pass
    assert (failure.value.kind, failure.value.status) == (kind, status)


async def test_stream_chat_unreachable_and_timeout():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    def stall(request):
        raise httpx.ReadTimeout("timed out", request=request)

    for handler, kind in ((refuse, "unreachable"), (stall, "timeout")):
        ups, client = make(handler)
        async with client:
            with pytest.raises(UpstreamError) as failure:
                async for _ in ups.stream_chat(
                    "m", [], None, context_size=4096, keep_alive=300, think=None
                ):
                    pass
        assert failure.value.kind == kind


def test_an_error_in_the_middle_of_an_answer_is_explained():
    error = UpstreamError("x", "error", detail="out of memory")
    assert explain(error, OLLAMA) == (
        "The language model server (Ollama) reported an error: out of memory"
    )


async def test_loaded_context_reads_the_list_of_loaded_models():
    ps = {
        "models": [
            {"name": "other:1b", "model": "other:1b", "context_length": 8192},
            {"name": "m:latest", "model": "m:latest", "context_length": 2048},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/ps"
        return httpx.Response(200, json=ps)

    ups, client = make(handler)
    async with client:
        assert await ups.loaded_context("m:latest", None) == 2048
        assert await ups.loaded_context("gone:1b", None) is None
    down, client = make(lambda r: httpx.Response(500))
    async with client:
        assert await down.loaded_context("m:latest", None) is None


async def test_check_model_and_voice():
    ups, client = make(fake_upstreams)
    async with client:
        assert await ups.check_model("second-model:7b", None) is None
        assert await ups.check_model("second-model:7b", "ollama.test") is None
        assert await ups.check_voice("Beta.wav") is None
        assert await ups.check_model("gone:1b", None) == (
            "The model “gone:1b” is not available on Ollama."
        )
        assert "Nobody.wav" in await ups.check_voice("Nobody.wav")


async def test_check_model_on_the_server_it_was_picked_from():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        assert await ups.check_model("small:1b", "cpu.test:11434") is None
        assert await ups.check_model("small:1b", "gpu.test:11434") == (
            "The model “small:1b” is not available on gpu.test:11434."
        )
        # Without a server, any server that has it will do.
        assert await ups.check_model("small:1b", None) is None
        # A server that cannot be asked does not block the change.
        assert await ups.check_model("small:1b", "down.test:11434") is None
        assert await ups.check_model("gone:1b", None) is None  # down.test may have it


async def test_list_all_models_keeps_the_servers_that_answer():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        listings = await ups.list_all_models()
    assert list(listings) == list(THREE)  # in the configured order
    assert listings["gpu.test:11434"] == ["big:70b", "shared:8b"]
    assert listings["cpu.test:11434"] == ["shared:8b", "small:1b"]
    assert isinstance(listings["down.test:11434"], UpstreamError)


# An /api/tags answer of a recent Ollama, with the details of each model.
DETAILED_TAGS = {
    "models": [
        {
            "name": "some-model:12b",
            "model": "some-model:12b",
            "size": 8_100_000_000,
            "digest": "abc",
            "details": {
                "format": "gguf",
                "family": "somefamily",
                "parameter_size": "12B",
                "quantization_level": "Q4_K_M",
            },
            "capabilities": ["completion", "tools", "thinking"],
        },
        # Ollama leaves out what it does not know.
        {
            "name": "registry.example/org/other-model:latest",
            "size": 2_000_000_000,
            "details": {"family": "", "parameter_size": "", "quantization_level": ""},
        },
    ]
}
PS = {"models": [{"name": "some-model:12b", "model": "some-model:12b", "size": 9_000_000_000}]}


def detailed(ps: httpx.Response | None) -> Callable[[httpx.Request], httpx.Response]:
    """An Ollama with ``DETAILED_TAGS``, answering ``/api/ps`` with ``ps`` (None: it
    cannot be reached)."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=DETAILED_TAGS)
        if ps is None:
            raise httpx.ConnectError("connection refused", request=request)
        return ps

    return handler


async def test_describe_models_gives_the_details_and_the_loaded_mark():
    ups, client = make(detailed(httpx.Response(200, json=PS)))
    async with client:
        assert await ups.describe_models() == [
            {
                "name": "some-model:12b",
                "size": 8_100_000_000,
                "parameter_size": "12B",
                "quantization_level": "Q4_K_M",
                "family": "somefamily",
                "capabilities": ["completion", "tools", "thinking"],
                "loaded": True,
                **OLLAMA_REASONING,
            },
            {
                "name": "registry.example/org/other-model:latest",
                "size": 2_000_000_000,
                "parameter_size": None,
                "quantization_level": None,
                "family": None,
                "capabilities": [],
                "loaded": False,
                **OLLAMA_REASONING,
            },
        ]
        # The names alone, for checking a model, need no /api/ps.
        assert await ups.list_models() == [
            "some-model:12b",
            "registry.example/org/other-model:latest",
        ]


# What every Ollama model offers of the Reasoning setting.
OLLAMA_REASONING = {"reasoning_choices": ["default", "on", "off"], "reasoning_default": None}


async def test_describe_models_of_an_old_server_without_details():
    ups, client = make(fake_upstreams)  # names only, and no /api/ps (404)
    async with client:
        assert await ups.describe_models() == [
            {
                "name": name,
                "size": None,
                "parameter_size": None,
                "quantization_level": None,
                "family": None,
                "capabilities": [],
                "loaded": False,
                **OLLAMA_REASONING,
            }
            for name in ("first-model:latest", "second-model:7b")
        ]


@pytest.mark.parametrize(
    "ps",
    [
        None,
        httpx.Response(500, text="boom"),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
async def test_describe_models_when_the_loaded_models_cannot_be_had(ps):
    ups, client = make(detailed(ps))
    async with client:
        models = await ups.describe_models()
    assert [m["name"] for m in models] == [m["name"] for m in DETAILED_TAGS["models"]]
    assert [m["loaded"] for m in models] == [False, False]
    assert models[0]["parameter_size"] == "12B"


async def test_describe_models_asks_for_both_lists_at_the_same_time():
    asked: list[str] = []
    both = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if len(asked) == 2:
            both.set()
        # Each answer waits until both were asked for, so asking one after the
        # other would time out here.
        await asyncio.wait_for(both.wait(), 1)
        return detailed(httpx.Response(200, json=PS))(request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    ups = Upstreams(ONE, "http://tts.test", client)
    async with client:
        models = await ups.describe_models()
    assert sorted(asked) == ["/api/ps", "/api/tags"]
    assert [m["loaded"] for m in models] == [True, False]


async def test_list_all_models_with_details_keeps_the_servers_that_answer():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        listings = await ups.list_all_models(details=True)
    assert list(listings) == list(THREE)
    assert [m["name"] for m in listings["gpu.test:11434"]] == ["big:70b", "shared:8b"]
    assert [m["name"] for m in listings["cpu.test:11434"]] == ["shared:8b", "small:1b"]
    assert all(not m["loaded"] for m in listings["cpu.test:11434"])
    assert isinstance(listings["down.test:11434"], UpstreamError)


async def test_resolve_server():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        # A stored server that is configured is used as it is, even when down.
        assert await ups.resolve_server("small:1b", "down.test:11434") == "down.test:11434"
        # None stored (an older session), or one no longer configured: the first
        # server that lists the model.
        assert await ups.resolve_server("small:1b", None) == "cpu.test:11434"
        assert await ups.resolve_server("shared:8b", "old.test:11434") == "gpu.test:11434"
        # Nobody has it: the first server, whose error then explains.
        assert await ups.resolve_server("gone:1b", None) == "gpu.test:11434"


async def test_side_requests_go_to_the_named_server():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.path))
        return three_servers(request)

    ups, client = make(handler, servers=THREE)
    async with client:
        reply = await ups.chat(
            "small:1b", [], 5, "cpu.test:11434", context_size=4096, keep_alive=300, think=None
        )
        assert reply == "from cpu.test"
        assert (
            await ups.warm_up_model("small:1b", "cpu.test:11434", context_size=4096, keep_alive=300)
            is None
        )
        message = await ups.warm_up_model(
            "small:1b", "gpu.test:11434", context_size=4096, keep_alive=300
        )
    assert seen == [
        ("cpu.test", "/api/chat"),
        ("cpu.test", "/api/generate"),
        ("gpu.test", "/api/generate"),
    ]
    # With several servers, messages say which one.
    assert message == (
        "The model “small:1b” is not available on the language model server (Ollama) at "
        "gpu.test:11434. Pick another in Settings."
    )


async def test_health_per_server():
    ups, client = make(three_servers, servers=THREE)
    async with client:
        assert await ups.ollama_health() == {
            "gpu.test:11434": True,
            "cpu.test:11434": True,
            "down.test:11434": False,
        }


# -- the LLM backends: each call goes to the backend of the server it names --


class FakeBackend(LLMBackend):
    """An LLM server that is not Ollama and has none of the extra capabilities:
    records what it is asked and answers from memory."""

    def __init__(self, name: str, client: httpx.AsyncClient) -> None:
        super().__init__(name, client)
        self.asked: list[tuple] = []

    def service(self, alone: bool) -> str:
        return "the fake server"

    async def list_models(self) -> list[str]:
        self.asked.append(("list_models",))
        return ["vendor/fake"]

    async def describe_models(self) -> list[dict]:
        self.asked.append(("describe_models",))
        return [{"name": "vendor/fake", "price": 1}]

    async def chat(
        self, model, messages, limit, *, context_size, keep_alive, think, fast_provider=True
    ) -> str:
        self.asked.append(("chat", model, context_size, think))
        return "from the fake"

    async def stream_chat(
        self, model, messages, *, context_size, keep_alive, think, fast_provider=True
    ):
        self.asked.append(("stream_chat", model, context_size, think))
        yield ChatPiece(reasoning="Hm.")
        yield ChatPiece(text="Hi.")
        yield ChatPiece(done=True, usage=Usage(3, 2, "fake usage"))


def with_fake(handler=three_servers) -> tuple[Upstreams, FakeBackend, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fake = FakeBackend("fake", client)
    return Upstreams(THREE, "http://tts.test", client, backends=[fake]), fake, client


async def test_each_call_goes_to_the_backend_of_its_server():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.path))
        return three_servers(request)

    ups, fake, client = with_fake(handler)
    async with client:
        assert list(ups.backends) == [*THREE, "fake"]  # after the Ollama servers
        assert isinstance(ups.backend("cpu.test:11434"), OllamaBackend)
        assert ups.backend(None) is ups.backend("gpu.test:11434")  # None: the first
        assert ups.backend("fake") is fake
        args = {"context_size": 4096, "keep_alive": 300, "think": None}
        assert await ups.chat("vendor/fake", [], 5, "fake", **args) == "from the fake"
        assert await ups.chat("small:1b", [], 5, "cpu.test:11434", **args) == "from cpu.test"
        pieces = [p async for p in ups.stream_chat("vendor/fake", [], "fake", **args)]
        assert await ups.list_models("fake") == ["vendor/fake"]
        assert await ups.describe_models("fake") == [{"name": "vendor/fake", "price": 1}]
        assert ups.service("fake") == "the fake server"
        # Several servers: an Ollama one is named by its host and port.
        assert ups.service("cpu.test:11434") == f"{OLLAMA} at cpu.test:11434"
    assert [p.text for p in pieces] == ["", "Hi.", ""]
    assert pieces[-1].usage == Usage(3, 2, "fake usage")
    assert fake.asked == [
        ("chat", "vendor/fake", 4096, None),
        ("stream_chat", "vendor/fake", 4096, None),
        ("list_models",),
        ("describe_models",),
    ]
    assert seen == [("cpu.test", "/api/chat")]


async def test_models_of_every_backend_are_listed_and_found():
    ups, fake, client = with_fake()
    async with client:
        listings = await ups.list_all_models()
        assert listings["fake"] == ["vendor/fake"]
        assert listings["cpu.test:11434"] == ["shared:8b", "small:1b"]
        # A stored server that is not configured is resolved as before: the first
        # server that lists the model, whichever kind it is.
        assert await ups.resolve_server("vendor/fake", "gone.test:11434") == "fake"
        assert await ups.resolve_server("vendor/fake", None) == "fake"
        assert await ups.resolve_server("small:1b", "gone.test:11434") == "cpu.test:11434"
        assert await ups.check_model("vendor/fake", "fake") is None
        assert await ups.check_model("vendor/fake", None) is None
        assert await ups.check_model("small:1b", "fake") == (
            "The model “small:1b” is not available on fake."
        )


async def test_an_unknown_server_is_not_guessed():
    ups, _, client = with_fake()
    async with client:
        # As before, a name that is not configured is resolved by the caller first
        # (see resolve_server); a call that names one fails.
        with pytest.raises(KeyError):
            ups.backend("gone.test:11434")
        with pytest.raises(KeyError):
            await ups.chat(
                "m", [], 5, "gone.test:11434", context_size=4096, keep_alive=300, think=None
            )


async def test_two_servers_with_one_name_are_refused():
    async with httpx.AsyncClient() as client:
        twin = FakeBackend("ollama.test", client)
        with pytest.raises(ValueError, match="two LLM servers"):
            Upstreams(ONE, "http://tts.test", client, backends=[twin])


async def test_what_a_backend_cannot_do_is_left_alone():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.path))
        return three_servers(request)

    ups, fake, client = with_fake(handler)
    async with client:
        for capability in (HEALTH, WARM_UP, UNLOAD, MEMORY, LOADED_CONTEXT):
            assert ups.can("gpu.test:11434", capability)
            assert not ups.can("fake", capability)
        # Nothing to load, nothing to unload, no context size to tell.
        args = {"context_size": 4096, "keep_alive": 300}
        assert await ups.warm_up_model("vendor/fake", "fake", **args) is None
        assert await ups.release("vendor/fake", "fake") is True
        assert await ups.loaded_context("vendor/fake", "fake") is None
        assert seen == []
        # The health check, the memory in use and "unload all" ask only the servers
        # that can answer them.
        assert list(await ups.ollama_health()) == list(THREE)
        assert list(await ups.memory_all()) == list(THREE)
        assert list(await ups.unload_all()) == list(THREE)
    assert fake.asked == []
