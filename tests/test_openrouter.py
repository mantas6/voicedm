"""The OpenRouter backend against a fake OpenRouter that speaks its wire format (see
``fakes.FakeOpenRouter``): the catalogue and the saved models, streamed and one-off
chat with the request options, usage, every way a request can fail and the plain
message for it, the reasoning setting as a request, and the key's status."""

import asyncio
import json
from contextlib import aclosing

import httpx
import pytest
from fakes import (
    BATCH,
    COST,
    FREE,
    LEVELS,
    MANDATORY,
    MANDATORY_NO_LEVELS,
    MANDATORY_REASONING,
    MUSIC,
    OFF_BY_DEFAULT,
    ON_ONLY,
    OPENROUTER_KEY,
    OPENROUTER_MODELS,
    PLAIN,
    ROUTER,
    WRONG_KEY,
    FakeOpenRouter,
    chunk,
    data_policy_refusal,
    or_error,
    sse,
    unknown_model,
)

from voicedm import openrouter
from voicedm.config import Secret
from voicedm.llm import ThinkOption
from voicedm.memory import llm_summariser
from voicedm.openrouter import (
    CHEAPEST,
    KeyFile,
    MemorySaved,
    ModelInfo,
    OpenRouterBackend,
    clean_key,
    key_hint,
    parse_catalogue,
    per_million,
    reasoning_choices,
    reasoning_default,
    reasoning_field,
    sse_events,
    think_option,
)
from voicedm.upstream import OPENROUTER, UpstreamError, Upstreams, explain, think_refused

URL = "http://openrouter.test/api/v1"
CATALOGUE = parse_catalogue(OPENROUTER_MODELS)


def backend_for(
    fake: FakeOpenRouter, *, saved=(), allow: bool = False
) -> tuple[OpenRouterBackend, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    backend = OpenRouterBackend(
        client,
        Secret(OPENROUTER_KEY),
        URL,
        allow_data_collection=allow,
        saved=MemorySaved([CATALOGUE[m] for m in saved]),
    )
    return backend, client


async def collect(stream) -> list:
    async with aclosing(stream) as pieces:
        return [piece async for piece in pieces]


def stream(
    backend: OpenRouterBackend, model: str = PLAIN, think=None, fast: bool = True, messages=None
):
    return backend.stream_chat(
        model,
        messages or [{"role": "user", "content": "Hi"}],
        context_size=4096,
        keep_alive=7200,
        think=think,
        fast_provider=fast,
    )


# -- the catalogue --


def test_the_catalogue_keeps_the_models_that_can_chat_and_write_text_alone():
    assert BATCH not in CATALOGUE  # batch only
    assert MUSIC not in CATALOGUE  # writes text and audio: a music model
    assert ROUTER not in CATALOGUE  # writes text and images: it may pick a picture model
    assert FREE in CATALOGUE and MANDATORY_NO_LEVELS in CATALOGUE
    assert len(CATALOGUE) == len(OPENROUTER_MODELS["data"]) - 3

    def listing(outputs):
        return {
            "id": "vendor/model",
            "endpoints": ["/api/v1/chat/completions"],
            "architecture": {"output_modalities": outputs},
        }

    assert ModelInfo.from_listing(listing(["text"])) is not None
    for outputs in (["image"], ["image", "text"], ["text", "audio"], ["text", "video"], []):
        assert ModelInfo.from_listing(listing(outputs)) is None
    assert ModelInfo.from_listing({"endpoints": ["/api/v1/chat/completions"]}) is None


def test_what_the_page_is_told_of_a_model():
    plain = CATALOGUE[PLAIN].describe()
    assert plain == {
        "id": PLAIN,
        "name": "MagicPath: Juice 1",
        "provider": "juice",
        "context_length": 32000,
        "prompt_price": pytest.approx(3.2),
        "completion_price": pytest.approx(17.6),
        "free": False,
        "created": plain["created"],
        "reasoning": None,
        "reasoning_choices": ["default"],
        "reasoning_default": None,
    }
    assert isinstance(plain["created"], int)
    levels = CATALOGUE[LEVELS].describe()
    assert levels["reasoning"] == {
        "efforts": ["max", "high", "low"],
        "default_effort": "high",
        "default_enabled": True,
        "mandatory": False,
    }
    assert levels["reasoning_choices"] == ["default", "max", "high", "low", "off"]
    assert levels["reasoning_default"] == "high"
    free = CATALOGUE[FREE].describe()
    assert (free["free"], free["prompt_price"], free["completion_price"]) == (True, 0.0, 0.0)
    alias = CATALOGUE[MANDATORY_NO_LEVELS].describe()
    assert alias["provider"] == "recursive"  # the ~ of an alias is not part of it
    # A router's price is "-1": not known in advance. (The routers OpenRouter lists
    # write images too, so this one is made to write text alone.)
    entry = next(e for e in OPENROUTER_MODELS["data"] if e["id"] == ROUTER)
    text_only = {**entry, "architecture": {**entry["architecture"], "output_modalities": ["text"]}}
    router = ModelInfo.from_listing(text_only).describe()
    assert (router["prompt_price"], router["completion_price"], router["free"]) == (
        None,
        None,
        False,
    )


def test_persistent_is_not_kept_as_a_level():
    info = CATALOGUE["openai/gpt-6.3-astra"]
    assert "persistent" not in info.reasoning
    assert info.describe()["reasoning_choices"] == [
        "default",
        "max",
        "xhigh",
        "high",
        "medium",
        "low",
    ]


@pytest.mark.parametrize(
    "price, expected",
    [
        ("0.0000015", 1.5),
        ("0", 0.0),
        ("-1", None),
        ("", None),
        (None, None),
        ("abc", None),
        (True, None),
    ],
)
def test_prices_per_million_tokens(price, expected):
    assert per_million(price) == (pytest.approx(expected) if expected is not None else None)


async def test_the_catalogue_is_fetched_once_and_kept():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    first = await backend.catalogue()
    second = await backend.catalogue()
    assert first is second and not first.stale and first.error is None
    assert set(first.models) == set(CATALOGUE)
    assert [(r["method"], r["path"]) for r in fake.requests] == [("GET", "/api/v1/models")]
    # The public list is read without the key.
    assert fake.requests[0]["key"] is False
    await backend.catalogue(fresh=True)
    assert len(fake.requests) == 2
    await client.aclose()


async def test_one_fetch_at_a_time():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    await asyncio.gather(*(backend.catalogue() for _ in range(5)))
    assert len(fake.requests) == 1
    await client.aclose()


async def test_an_old_catalogue_is_fetched_again(monkeypatch):
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    catalogue = await backend.catalogue()
    catalogue.fetched_at -= openrouter.CATALOGUE_TTL + 1
    assert catalogue.stale
    await backend.catalogue()
    assert len(fake.requests) == 2
    await client.aclose()


async def test_a_failed_fetch_keeps_the_old_copy_marked_stale():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    await backend.catalogue()
    fake.down = True
    kept = await backend.catalogue(fresh=True)
    assert kept.stale and kept.error == "Cannot reach OpenRouter."
    assert set(kept.models) == set(CATALOGUE)
    fake.down = False
    fresh = await backend.catalogue(fresh=True)
    assert fresh.error is None and not fresh.stale
    await client.aclose()


async def test_a_failed_fetch_without_a_copy_is_an_error_and_not_retried_at_once():
    fake = FakeOpenRouter()
    fake.down = True
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await backend.catalogue()
    assert caught.value.kind == "unreachable"
    with pytest.raises(UpstreamError):
        await backend.catalogue()  # within the minute: not asked again
    assert len(fake.requests) == 1
    with pytest.raises(UpstreamError):
        await backend.catalogue(fresh=True)  # someone asks: asked again
    assert len(fake.requests) == 2
    await client.aclose()


async def test_an_unusable_catalogue_answer():
    fake = FakeOpenRouter(models={"models": []})
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await backend.catalogue()
    assert caught.value.kind == "invalid"
    await client.aclose()


# -- the saved models --


async def test_the_saved_models_are_its_models_and_need_no_request():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake, saved=[LEVELS, PLAIN])
    assert await backend.list_models() == [LEVELS, PLAIN]
    described = await backend.describe_models()
    assert [m["name"] for m in described] == [LEVELS, PLAIN]
    first = described[0]
    assert first["title"] == "DeepSeek: DeepSeek V4.1 Flash 1214"
    assert first["capabilities"] == ["thinking"] and described[1]["capabilities"] == []
    assert (first["loaded"], first["size"], first["offered"], first["known"]) == (
        False,
        None,
        None,
        True,
    )
    assert first["reasoning_choices"] == ["default", "max", "high", "low", "off"]
    assert fake.requests == []
    await client.aclose()


async def test_reading_the_catalogue_updates_the_saved_models():
    fake = FakeOpenRouter()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    saved = MemorySaved([ModelInfo.unknown(PLAIN), ModelInfo.unknown("vendor/gone")])
    backend = OpenRouterBackend(client, Secret(OPENROUTER_KEY), URL, saved=saved)
    before = {m["name"]: m for m in await backend.describe_models()}
    assert before[PLAIN]["known"] is False and before[PLAIN]["title"] == PLAIN
    assert before[PLAIN]["reasoning_choices"][0] == "default"  # unknown: anything goes
    await backend.catalogue()
    after = {m["name"]: m for m in await backend.describe_models()}
    assert after[PLAIN]["known"] and after[PLAIN]["title"] == "MagicPath: Juice 1"
    assert after[PLAIN]["context_length"] == 32000 and after[PLAIN]["offered"] is True
    assert after["vendor/gone"]["offered"] is False
    await client.aclose()


async def test_whether_it_has_a_model():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake, saved=[PLAIN])
    assert await backend.has_model(PLAIN) is True
    assert fake.requests == []  # a saved model is taken as it is
    assert await backend.has_model(LEVELS) is True
    assert await backend.has_model("vendor/none") is False
    assert await backend.has_model(BATCH) is False
    fake.down = True
    backend, client2 = backend_for(fake)
    assert await backend.has_model(LEVELS) is None  # cannot tell
    await client.aclose()
    await client2.aclose()


async def test_the_context_length_of_a_model():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    assert await backend.context_length(PLAIN) == 32000
    assert await backend.context_length("vendor/none") is None
    await client.aclose()


# -- streamed chat --


async def test_a_streamed_reply_piece_by_piece_with_its_usage():
    # A comment line, as OpenRouter may send while a model starts.
    fake = FakeOpenRouter([[":", ("reasoning", "Let me see."), "Hello", " there."]])
    backend, client = backend_for(fake)
    pieces = await collect(stream(backend))
    assert [(p.text, p.reasoning, p.done) for p in pieces] == [
        ("", "Let me see.", False),
        ("Hello", "", False),
        (" there.", "", False),
        ("", "", True),
    ]
    usage = pieces[-1].usage
    assert (usage.prompt_tokens, usage.reply_tokens, usage.cost, usage.reasoning_tokens) == (
        120,
        10,
        COST,
        3,
    )
    assert "100 cached" in usage.detail and "cost 0.000420 credits" in usage.detail
    assert "TestProvider" in usage.detail
    assert fake.requests[0]["key"] is True
    await client.aclose()


async def test_the_request_asks_providers_to_keep_nothing_and_for_the_fastest():
    fake = FakeOpenRouter([["One."], ["Two."]])
    backend, client = backend_for(fake)
    await collect(stream(backend))
    await collect(stream(backend, fast=False))
    first, second = fake.chats
    assert first == {
        "model": PLAIN,
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
        "provider": {"data_collection": "deny", "sort": "latency"},
    }
    assert second["provider"] == {"data_collection": "deny"}
    # No max_tokens: reasoning counts against it. No usage: it comes anyway.
    assert "max_tokens" not in first and "usage" not in first and "reasoning" not in first
    await client.aclose()


async def test_a_reply_to_go_on_with_is_sent_without_its_trailing_space():
    fake = FakeOpenRouter([["and every morning"]])
    backend, client = backend_for(fake)
    messages = [
        {"role": "user", "content": "A story, please."},
        {"role": "assistant", "content": "Miso lived above a bakery, "},
    ]
    await collect(
        backend.stream_chat(PLAIN, messages, context_size=8192, keep_alive=-1, think=None)
    )
    assert fake.chats[0]["messages"][-1] == {
        "role": "assistant",
        "content": "Miso lived above a bakery,",
    }
    assert messages[-1]["content"].endswith(", ")  # the call's own is left as it was
    await client.aclose()


async def test_with_data_collection_allowed_and_no_preference_no_provider_is_sent():
    fake = FakeOpenRouter([["One."], ["Two."]])
    backend, client = backend_for(fake, allow=True)
    await collect(stream(backend, fast=False))
    await collect(stream(backend))
    assert "provider" not in fake.chats[0]
    assert fake.chats[1]["provider"] == {"sort": "latency"}
    await client.aclose()


async def test_server_sent_events_by_the_rules():
    async def lines(*items):
        for item in items:
            yield item

    events = [
        e
        async for e in sse_events(
            lines(
                ": OPENROUTER PROCESSING",
                "",
                'data:{"a":1}',
                "",
                "event: x",
                "data: two",
                "data: lines",
                "",
                "id: 3",
                "data: last",
            )
        )
    ]
    assert events == ['{"a":1}', "two\nlines", "last"]


async def test_a_stream_without_done_after_its_end_is_complete():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)

    def handler(request):
        body = b"".join(
            [sse(chunk(PLAIN, {"content": "Hi."})), sse(chunk(PLAIN, {"content": ""}, "stop"))]
        )
        return httpx.Response(200, content=body)

    client2 = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenRouterBackend(client2, Secret(OPENROUTER_KEY), URL)
    pieces = await collect(stream(backend))
    assert [p.text for p in pieces] == ["Hi.", ""] and pieces[-1].done
    assert pieces[-1].usage is None
    await client.aclose()
    await client2.aclose()


async def test_a_stream_cut_off_before_its_end_is_an_error():
    fake = FakeOpenRouter([["Once upon", "cut"]])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    assert caught.value.kind == "cut"
    assert explain(caught.value, OPENROUTER, PLAIN) == (
        "OpenRouter stopped answering before the reply was complete."
    )
    await client.aclose()


async def test_an_error_in_the_middle_of_the_stream():
    fake = FakeOpenRouter([["Once upon", RuntimeError("Provider disconnected unexpectedly")]])
    backend, client = backend_for(fake)
    seen = []
    with pytest.raises(UpstreamError) as caught:
        async with aclosing(stream(backend)) as pieces:
            async for piece in pieces:
                seen.append(piece.text)
    assert seen == ["Once upon"]
    error = caught.value
    assert (error.kind, error.status, error.detail) == (
        "error",
        502,
        "Provider disconnected unexpectedly",
    )
    assert error.meta["error_type"] == "provider_unavailable"
    assert explain(error, OPENROUTER, PLAIN) == (
        "OpenRouter reported an error: Provider disconnected unexpectedly"
    )
    await client.aclose()


async def test_an_interruption_closes_the_stream():
    hold = asyncio.Event()
    fake = FakeOpenRouter([["One.", hold, " Two."]])
    backend, client = backend_for(fake)
    async with aclosing(stream(backend)) as pieces:
        async for piece in pieces:
            assert piece.text == "One."
            break
    assert fake.streams[0].closed_early
    await client.aclose()


async def test_an_unusable_piece_is_an_error():
    def handler(request):
        return httpx.Response(200, content=b"data: {not json\n\n")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenRouterBackend(client, Secret(OPENROUTER_KEY), URL)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    assert caught.value.kind == "invalid"
    await client.aclose()


async def test_unreachable_and_timeout():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    def stall(request):
        raise httpx.ReadTimeout("slow", request=request)

    for handler, kind, message in (
        (refuse, "unreachable", "Cannot reach OpenRouter."),
        (stall, "timeout", "OpenRouter did not answer in time."),
    ):
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        backend = OpenRouterBackend(client, Secret(OPENROUTER_KEY), URL)
        with pytest.raises(UpstreamError) as caught:
            await collect(stream(backend))
        assert caught.value.kind == kind
        assert explain(caught.value, OPENROUTER) == message
        await client.aclose()


@pytest.mark.parametrize(
    "response, message",
    [
        (
            or_error(401, WRONG_KEY),
            "OpenRouter does not accept the stored key. Add a working key in Settings.",
        ),
        (
            or_error(402, "Insufficient credits", error_type="payment_required"),
            "The OpenRouter account is out of credits.",
        ),
        (
            or_error(
                403,
                "Key limit exceeded. $20.00 of $20.00 used.",
                limit_source="openrouter_key_limit",
            ),
            "The OpenRouter key has reached its spending limit.",
        ),
        (
            or_error(403, "Input flagged for violence", error_type="content_policy_violation"),
            "The provider refused the request: Input flagged for violence",
        ),
        (
            or_error(403, "Request blocked: prompt injection patterns detected"),
            "OpenRouter refused the request: Request blocked: prompt injection patterns detected",
        ),
        (
            or_error(
                429, "Rate limit exceeded: free-models-per-min", error_type="rate_limit_exceeded"
            ),
            "OpenRouter is limiting requests; try again in a moment. Free models allow only "
            "a few requests a minute and a day.",
        ),
        (
            data_policy_refusal(),
            f"No provider of “{PLAIN}” takes requests without keeping them, so it cannot be "
            "used here. Pick another model in Settings.",
        ),
        (
            # Recognised by its routing step alone, should the words change.
            or_error(404, "Something else", failed_routing_step="Filter by Data Policy"),
            f"No provider of “{PLAIN}” takes requests without keeping them, so it cannot be "
            "used here. Pick another model in Settings.",
        ),
        (
            or_error(404, "No allowed providers are available for the selected model."),
            f"OpenRouter has no provider for “{PLAIN}” now: No allowed providers are "
            "available for the selected model.",
        ),
        (
            unknown_model(PLAIN),
            f"OpenRouter does not know the model “{PLAIN}”. Pick another in Settings.",
        ),
        (
            or_error(400, "Invalid request", error_type="invalid_request"),
            "OpenRouter returned an error (HTTP 400): Invalid request",
        ),
        (
            or_error(502, "Provider returned error", error_type="provider_unavailable"),
            "OpenRouter reported an error: Provider returned error",
        ),
        (
            httpx.Response(500, text="<html>Internal</html>"),
            "OpenRouter reported an error: <html>Internal</html>",
        ),
    ],
)
async def test_errors_before_the_stream_starts_in_plain_words(response, message):
    fake = FakeOpenRouter([response])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    assert caught.value.kind == "status" and caught.value.status == response.status_code
    assert explain(caught.value, OPENROUTER, PLAIN) == message
    await client.aclose()


async def test_the_key_is_cleaned_from_error_text():
    fake = FakeOpenRouter([or_error(400, f"Bad key {OPENROUTER_KEY} given")])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    for text in (
        str(caught.value),
        caught.value.detail,
        repr(caught.value),
        explain(caught.value, OPENROUTER),
    ):
        assert OPENROUTER_KEY not in text
    assert "Bad key [key] given" in caught.value.detail
    await client.aclose()


# -- one-off chat --


async def test_a_one_off_chat_returns_the_text():
    fake = FakeOpenRouter(["A summary."])
    backend, client = backend_for(fake)
    text = await backend.chat(
        PLAIN,
        [{"role": "user", "content": "Sum up"}],
        5,
        context_size=4096,
        keep_alive=0,
        think=None,
    )
    assert text == "A summary."
    assert (
        fake.chats[0]["stream"] is False and fake.chats[0]["provider"]["data_collection"] == "deny"
    )
    await client.aclose()


async def test_a_one_off_chat_with_an_error_under_http_200():
    def handler(request):
        return httpx.Response(
            200, json={"id": "gen-1", "error": {"code": 502, "message": "Upstream died"}}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenRouterBackend(client, Secret(OPENROUTER_KEY), URL)
    with pytest.raises(UpstreamError) as caught:
        await backend.chat(PLAIN, [], 5, context_size=4096, keep_alive=0, think=None)
    assert (caught.value.kind, caught.value.status, caught.value.detail) == (
        "error",
        502,
        "Upstream died",
    )
    await client.aclose()


async def test_a_one_off_chat_failing():
    fake = FakeOpenRouter([or_error(402, "Insufficient credits")])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await backend.chat(PLAIN, [], 5, context_size=4096, keep_alive=0, think=None)
    assert explain(caught.value, OPENROUTER) == "The OpenRouter account is out of credits."
    await client.aclose()


# -- reasoning --


@pytest.mark.parametrize(
    "model, choices, default",
    [
        (PLAIN, ("default",), None),
        (LEVELS, ("default", "max", "high", "low", "off"), "high"),
        (MANDATORY, ("default", "max", "xhigh", "high", "medium", "low", "minimal"), "max"),
        (ON_ONLY, ("default", "on", "off"), None),
        (
            OFF_BY_DEFAULT,
            ("default", "max", "xhigh", "high", "medium", "low", "minimal", "off"),
            "off",
        ),
        (MANDATORY_NO_LEVELS, ("default", "on"), "on"),
    ],
)
def test_the_reasoning_choices_of_each_kind_of_model(model, choices, default):
    reasoning = CATALOGUE[model].reasoning
    assert reasoning_choices(reasoning) == choices
    assert reasoning_default(reasoning) == default


def test_a_model_that_takes_every_level():
    reasoning = {"mandatory": False, "supported_efforts": None}
    assert reasoning_choices(reasoning) == (
        "default",
        "max",
        "xhigh",
        "high",
        "medium",
        "low",
        "minimal",
        "off",
    )
    assert reasoning_field(False, ModelInfo("m", "m", reasoning=reasoning)) == {"effort": "none"}


def test_a_model_whose_details_are_unknown_offers_everything():
    assert len(reasoning_choices(None, known=False)) == 9


@pytest.mark.parametrize(
    "setting, side, value",
    [
        ("default", False, None),
        ("on", False, True),
        ("off", False, False),
        ("high", False, "high"),
        ("minimal", False, "minimal"),
        ("default", True, CHEAPEST),
        ("high", True, CHEAPEST),
        ("off", True, CHEAPEST),
    ],
)
def test_the_setting_as_a_think_value(setting, side, value):
    assert think_option(setting, side=side) == value


@pytest.mark.parametrize(
    "think, model, field",
    [
        (None, LEVELS, None),
        (True, ON_ONLY, {"enabled": True}),
        ("high", LEVELS, {"effort": "high"}),
        (False, LEVELS, {"effort": "none"}),
        (False, ON_ONLY, {"enabled": False}),  # no levels listed
        (False, None, {"enabled": False}),  # not known
        (CHEAPEST, LEVELS, {"effort": "none"}),
        (CHEAPEST, ON_ONLY, {"enabled": False}),
        (CHEAPEST, MANDATORY, {"effort": "minimal"}),
        (CHEAPEST, "~google/gemini-hydrogen-latest", {"effort": "low"}),
        (CHEAPEST, MANDATORY_NO_LEVELS, None),
        (CHEAPEST, PLAIN, None),
        (CHEAPEST, None, None),
    ],
)
def test_the_think_value_as_a_request(think, model, field):
    info = CATALOGUE[model] if model else None
    assert reasoning_field(think, info) == field


async def test_off_and_the_least_reasoning_use_what_is_known_of_the_model():
    fake = FakeOpenRouter([["One."], ["Two."], ["Three."]])
    backend, client = backend_for(fake)
    await collect(stream(backend, LEVELS, think="low"))
    assert fake.requests[-1]["path"].endswith("/chat/completions")  # a level needs no details
    await collect(stream(backend, LEVELS, think=False))
    # The details came from the catalogue, read for it.
    assert [r["path"] for r in fake.requests][1:] == ["/api/v1/models", "/api/v1/chat/completions"]
    await collect(stream(backend, MANDATORY, think=CHEAPEST))
    assert [c.get("reasoning") for c in fake.chats] == [
        {"effort": "low"},
        {"effort": "none"},
        {"effort": "minimal"},
    ]
    await client.aclose()


async def test_a_refused_reasoning_is_recognised():
    """OpenRouter refuses turning off the reasoning of a model that always reasons;
    any other setting it takes (a level the model does not list is mapped)."""
    fake = FakeOpenRouter([["Fine."]])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend, MANDATORY, think=False))
    assert fake.chats[0]["reasoning"] == {"enabled": False}
    assert caught.value.status == 400 and think_refused(caught.value)
    assert caught.value.detail == MANDATORY_REASONING
    await collect(stream(backend, MANDATORY, think="high"))
    await client.aclose()


async def test_a_wrong_key_is_refused_as_openrouter_does():
    fake = FakeOpenRouter()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    backend = OpenRouterBackend(client, Secret("sk-or-v1-wrong"), URL)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    assert caught.value.status == 401 and caught.value.detail == WRONG_KEY
    await client.aclose()


async def test_the_answer_is_read_without_its_other_fields():
    """An error answer can name the account (``user_id``); only its message is kept."""
    fake = FakeOpenRouter([unknown_model("vendor/nothing")])
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    error = caught.value
    for text in (str(error), error.detail, repr(error), explain(error, OPENROUTER, PLAIN)):
        assert "user_0123456789" not in text
    await client.aclose()


@pytest.mark.parametrize(
    "error, refused",
    [
        (UpstreamError("x", "status", 400, "Reasoning is mandatory for this endpoint"), True),
        (UpstreamError("x", "status", 400, "Invalid reasoning effort: xhigh"), True),
        (UpstreamError("x", "error", 400, "Unsupported value for reasoning.effort"), True),
        (UpstreamError("x", "status", 400, "Invalid model specified"), False),
        (UpstreamError("x", "status", 404, "No endpoints found that support reasoning"), False),
        (UpstreamError("x", "status", 429, "Too many reasoning requests"), False),
        (UpstreamError("x", "error", 502, "reasoning provider down"), False),
        (UpstreamError("x", "error", None, "reasoning failed"), False),
        (UpstreamError("x", "status", 400, '"vendor/reasoning-model" is not a valid model'), False),
    ],
)
def test_which_errors_refuse_the_reasoning(error, refused):
    assert think_refused(error) is refused


# -- the key --


async def test_the_key_status_without_the_key():
    fake = FakeOpenRouter()
    backend, client = backend_for(fake)
    status = await backend.key_status()
    assert status == {
        "valid": True,
        "error": None,
        "limit": 20.0,
        "limit_remaining": 17.5,
        "limit_reset": "monthly",
        "usage": 2.5,
        "is_free_tier": False,
        "expires_at": "2027-06-30T00:00:00Z",
    }
    assert [(r["path"], r["key"]) for r in fake.requests] == [("/api/v1/key", True)]
    assert "sk-or" not in json.dumps(status)  # not even the label's part of it
    await client.aclose()


async def test_a_key_without_a_limit_or_an_end():
    fake = FakeOpenRouter()
    fake.key_data.update(limit=None, limit_remaining=None, expires_at=None)
    backend, client = backend_for(fake)
    status = await backend.key_status()
    assert (status["limit"], status["limit_remaining"], status["expires_at"]) == (None,) * 3
    await client.aclose()


async def test_a_key_that_is_not_accepted():
    fake = FakeOpenRouter()
    fake.key = "sk-or-v1-another"
    backend, client = backend_for(fake)
    status = await backend.key_status()
    assert status == {
        "valid": False,
        "error": "OpenRouter does not accept the stored key. Add a working key in Settings.",
    }
    await client.aclose()


async def test_a_key_not_stored_yet_can_be_checked():
    fake = FakeOpenRouter()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    backend = OpenRouterBackend(client, None, URL)
    assert not backend.present
    assert (await backend.key_status(Secret(OPENROUTER_KEY)))["valid"]
    assert not (await backend.key_status(Secret("sk-or-v1-wrong")))["valid"]
    await client.aclose()


async def test_the_key_status_when_openrouter_is_down():
    fake = FakeOpenRouter()
    fake.down = True
    backend, client = backend_for(fake)
    with pytest.raises(UpstreamError):
        await backend.key_status()
    await client.aclose()


def test_the_backend_wants_its_key_hidden():
    with pytest.raises(TypeError):
        OpenRouterBackend(httpx.AsyncClient(), OPENROUTER_KEY, URL)  # type: ignore[arg-type]


async def test_without_a_key_nothing_is_sent_and_a_reply_says_what_is_missing():
    fake = FakeOpenRouter([["Hi."]])
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    backend = OpenRouterBackend(client, None, URL, saved=MemorySaved([CATALOGUE[PLAIN]]))
    with pytest.raises(UpstreamError) as caught:
        await collect(stream(backend))
    assert caught.value.kind == "nokey"
    assert explain(caught.value, OPENROUTER, PLAIN) == (
        f"“{PLAIN}” is an OpenRouter model, and no OpenRouter key is stored. Add one in "
        "Settings, or pick another model."
    )
    assert fake.requests == []
    # The catalogue needs no key.
    assert PLAIN in (await backend.catalogue()).models
    backend.set_key(Secret(OPENROUTER_KEY))
    assert [p.text for p in await collect(stream(backend))][0] == "Hi."
    await client.aclose()


@pytest.mark.parametrize(
    ("pasted", "message"),
    [
        ("", "Paste an OpenRouter key."),
        ("  \n ", "Paste an OpenRouter key."),
        ("x" * 501, "That is too long to be an OpenRouter key."),
        ("sk-or-v1-abc def", "An OpenRouter key has no spaces in it; paste the key alone."),
        (
            "sk-or-v1-abcdé",
            "That is not an OpenRouter key: it has characters a key does not have.",
        ),
    ],
)
def test_a_pasted_value_that_cannot_be_a_key(pasted, message):
    with pytest.raises(ValueError) as caught:
        clean_key(pasted)
    assert str(caught.value) == message


def test_a_pasted_key_is_trimmed_and_needs_no_prefix():
    assert clean_key(f"  {OPENROUTER_KEY}\n").reveal() == OPENROUTER_KEY
    assert clean_key("another-kind-of-key-1234").reveal() == "another-kind-of-key-1234"
    assert key_hint(Secret(OPENROUTER_KEY)) == "…hown"
    assert key_hint(Secret("short")) == "…"
    assert key_hint(None) is None


def test_the_key_file_is_private_and_written_whole(tmp_path):
    keys = KeyFile.in_dir(tmp_path / "data")
    assert keys.load() is None
    keys.store(Secret(OPENROUTER_KEY))
    assert keys.path.stat().st_mode & 0o777 == 0o600
    assert keys.load() == Secret(OPENROUTER_KEY)
    keys.store(Secret("sk-or-v1-the-next-one-0000"))
    assert keys.load() == Secret("sk-or-v1-the-next-one-0000")
    assert [p.name for p in keys.path.parent.iterdir()] == ["openrouter-key"]  # no leftovers
    assert keys.remove() is True
    assert keys.remove() is False
    assert keys.load() is None


def test_a_key_file_others_could_read_is_made_private(tmp_path):
    keys = KeyFile(tmp_path / "openrouter-key")
    keys.path.write_text(OPENROUTER_KEY)
    keys.path.chmod(0o644)
    assert keys.load() == Secret(OPENROUTER_KEY)
    assert keys.path.stat().st_mode & 0o777 == 0o600


def test_a_key_file_that_holds_no_key_leaves_openrouter_off(tmp_path):
    keys = KeyFile(tmp_path / "openrouter-key")
    keys.path.write_text("two words\n")
    keys.path.chmod(0o600)
    assert keys.load() is None
    (tmp_path / "dir").mkdir()
    assert KeyFile(tmp_path / "dir").load() is None  # cannot be read


# -- among the other servers --


def with_ollama(
    fake: FakeOpenRouter, tags: dict | None, *, saved=()
) -> tuple[Upstreams, httpx.AsyncClient]:
    def handler(request: httpx.Request):
        if request.url.host == "openrouter.test":
            return fake(request)
        if tags is None:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, json=tags)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    backend = OpenRouterBackend(
        client, Secret(OPENROUTER_KEY), URL, saved=MemorySaved([CATALOGUE[m] for m in saved])
    )
    return Upstreams(
        {"ollama.test": "http://ollama.test"}, "http://tts.test", client, backends=[backend]
    ), client


async def test_openrouter_is_named_openrouter_and_has_nothing_to_load():
    upstreams, client = with_ollama(FakeOpenRouter(), {"models": []})
    assert list(upstreams.backends) == ["ollama.test", "openrouter"]
    assert upstreams.service("openrouter") == "OpenRouter"
    assert upstreams.backend("openrouter").capabilities == frozenset()
    assert (
        await upstreams.warm_up_model(PLAIN, "openrouter", context_size=4096, keep_alive=0) is None
    )
    assert await upstreams.release(PLAIN, "openrouter")
    assert upstreams.llm_health({"ollama.test": False}) == {
        "ollama.test": False,
        "openrouter": True,
    }
    await client.aclose()


async def test_a_first_session_takes_openrouter_only_when_ollama_has_nothing():
    fake = FakeOpenRouter()
    tags = {"models": [{"name": "local:7b"}]}
    upstreams, client = with_ollama(fake, tags, saved=[PLAIN])
    assert await upstreams.resolve_model(None) == ("local:7b", "ollama.test")
    await client.aclose()
    upstreams, client = with_ollama(fake, {"models": []}, saved=[PLAIN])
    assert await upstreams.resolve_model(None) == (PLAIN, "openrouter")
    await client.aclose()
    # Ollama down: not a reason to send the conversation to OpenRouter.
    upstreams, client = with_ollama(fake, None, saved=[PLAIN])
    with pytest.raises(UpstreamError) as caught:
        await upstreams.resolve_model(None)
    assert caught.value.kind == "unreachable"
    await client.aclose()
    assert fake.requests == []


async def test_checking_a_model_on_openrouter():
    fake = FakeOpenRouter()
    upstreams, client = with_ollama(fake, {"models": [{"name": "local:7b"}]})
    assert await upstreams.check_model(LEVELS, "openrouter") is None
    assert await upstreams.check_model("vendor/none", "openrouter") == (
        "The model “vendor/none” is not available on OpenRouter."
    )
    assert await upstreams.check_model("vendor/none", None) == (
        "The model “vendor/none” is not available on any server."
    )
    fake.down = True
    upstreams, client2 = with_ollama(fake, {"models": []})
    assert await upstreams.check_model("vendor/none", "openrouter") is None  # cannot tell
    await client.aclose()
    await client2.aclose()


async def test_openrouter_alone():
    fake = FakeOpenRouter()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    backend = OpenRouterBackend(client, Secret(OPENROUTER_KEY), URL)
    upstreams = Upstreams({}, "http://tts.test", client, backends=[backend])
    assert upstreams.first_server == "openrouter"
    assert await upstreams.ollama_health() == {}
    with pytest.raises(UpstreamError) as caught:
        await upstreams.resolve_model(None)
    assert explain(caught.value, upstreams.service()) == (
        "No OpenRouter models are saved. Save one from the OpenRouter catalogue."
    )
    assert await upstreams.check_model("vendor/none", None) == (
        "The model “vendor/none” is not available on OpenRouter."
    )
    await client.aclose()


async def test_the_context_limit_of_a_model_on_each_server():
    fake = FakeOpenRouter()
    upstreams, client = with_ollama(fake, {"models": []})
    assert await upstreams.context_limit(PLAIN, "openrouter") == 32000
    await client.aclose()


# -- the reasoning setting in a call --


async def summaries_on(fake: FakeOpenRouter, model: str, settings: list[str], think) -> list[str]:
    backend, client = backend_for(fake, saved=(model,))
    upstreams = Upstreams({}, "http://tts.test", client, backends=[backend])
    current = {"reasoning": settings[0]}
    summarise = llm_summariser(
        upstreams,
        lambda: model,
        "Summarise.",
        5,
        lambda: "openrouter",
        lambda: 4096,
        lambda: 300,
        lambda: current["reasoning"],
        think,
        lambda: False,
    )
    written = []
    for reasoning in settings:
        current["reasoning"] = reasoning
        written.append(await summarise("", [{"role": "user", "content": "Hi"}]))
    await client.aclose()
    return written


@pytest.mark.parametrize(
    ("model", "reasoning"),
    [
        (PLAIN, None),  # nothing to turn down
        (LEVELS, {"effort": "none"}),
        (ON_ONLY, {"enabled": False}),
        (MANDATORY, {"effort": "minimal"}),  # the least it takes
        (MANDATORY_NO_LEVELS, None),
    ],
)
async def test_summaries_ask_for_the_least_reasoning_the_model_takes(model, reasoning):
    fake = FakeOpenRouter(["S", "S"])
    told: list[str] = []
    written = await summaries_on(fake, model, ["default", "high"], ThinkOption(told.append))
    assert written == ["S", "S"]
    assert [c.get("reasoning") for c in fake.chats] == [reasoning, reasoning]
    assert all("provider" not in c or "sort" not in c["provider"] for c in fake.chats)
    assert told == []


async def test_off_refused_by_a_model_that_always_reasons_is_left_out_and_told():
    fake = FakeOpenRouter(["S", "S"])
    told: list[str] = []
    think = ThinkOption(told.append)
    backend, client = backend_for(fake, saved=(MANDATORY,))
    upstreams = Upstreams({}, "http://tts.test", client, backends=[backend])
    think.option = upstreams.think_option
    value = think.value("off", MANDATORY, "openrouter")
    with pytest.raises(UpstreamError) as caught:
        await upstreams.chat(
            MANDATORY, [], 5, "openrouter", context_size=1, keep_alive=0, think=value
        )
    assert think.refused(caught.value, value, MANDATORY, "openrouter")
    assert think.value("off", MANDATORY, "openrouter") is None
    assert told == [
        f"The server does not take Reasoning “Off” for the model “{MANDATORY}”, so the "
        "setting is left out and the model does what it does by default."
    ]
    await client.aclose()


def test_a_refused_level_is_left_out_and_told_by_its_name():
    told: list[str] = []
    think = ThinkOption(told.append, option=lambda reasoning, server, side=False: reasoning)
    error = UpstreamError("x", "status", 400, "Invalid reasoning effort: xhigh")
    assert think.value("xhigh", "m", "openrouter") == "xhigh"
    assert think.refused(error, "xhigh", "m", "openrouter")
    assert think.value("xhigh", "m", "openrouter") is None
    assert told == [
        "The server does not take Reasoning “Extra high” for the model “m”, so the setting "
        "is left out and the model does what it does by default."
    ]


def test_the_least_reasoning_refused_is_left_out_without_a_word():
    told: list[str] = []
    think = ThinkOption(told.append, option=lambda reasoning, server, side=False: CHEAPEST)
    error = UpstreamError("x", "status", 400, "Reasoning is mandatory for this endpoint")
    assert think.refused(error, CHEAPEST, "m", "openrouter")
    assert think.value("default", "m", "openrouter", side=True) is None
    assert told == []
