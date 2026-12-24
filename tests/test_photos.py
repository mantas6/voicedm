"""Photos sent into a call: the photo settings, the request to the photo model on
an Ollama server (the picture and the prompt, nothing of the conversation),
its errors in plain words, the description going into the call as the user's turn
marked as a photo, and the picture never kept or logged."""

import base64
import json
import logging
import struct
import zlib
from pathlib import Path

import httpx
import pytest
from fakes import FakeBot, make_offer
from fastapi.testclient import TestClient
from loguru import logger

from voicedm.app import create_app
from voicedm.config import Config
from voicedm.photos import (
    CAMERA_INTRO,
    DEFAULT_CAMERA_WORDING,
    DEFAULT_PHOTO_PROMPT,
    DEFAULT_PHOTO_WORDING,
    MAX_PHOTO_BYTES,
    PHOTO_CONTEXT,
    PHOTO_END,
    PHOTO_INTRO,
    PHOTO_KEEP_ALIVE,
    PHOTO_KEEP_ALIVES,
    PHOTO_REASONING_TIMEOUT,
    PHOTO_REASONING_TOKENS,
    PHOTO_REPLY_TOKENS,
    PHOTO_TIMEOUT,
    PHOTO_WORDING_LENGTH,
    describe,
    picture_type,
    shown,
    stored_photo_prompt,
    tidy,
    wording_problem,
    wrap,
)
from voicedm.storage import PHOTO, Storage, auto_title


def tiny_png() -> bytes:
    """A 2 by 2 picture, red and blue, as a real PNG."""

    def part(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    rows = b"\x00\xff\x00\x00\x00\x00\xff" * 2  # each row: no filter, red, blue
    return (
        b"\x89PNG\r\n\x1a\n"
        + part(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + part(b"IDAT", zlib.compress(rows))
        + part(b"IEND", b"")
    )


PICTURE = tiny_png()
JPEG = b"\xff\xd8\xff\xe0" + b"made-up picture data" * 10
DESCRIPTION = "A red square beside a blue one, on nothing else."

# An Ollama with a chat model, a model that can see, and one whose capabilities only
# /api/show tells (as an Ollama from before /api/tags listed them).
TAGS = {
    "models": [
        {"name": "chat-model:8b", "digest": "d1", "capabilities": ["completion", "tools"]},
        {"name": "eyes:4b", "digest": "d2", "capabilities": ["completion", "vision"]},
        {"name": "older-eyes:7b", "digest": "d3"},
    ]
}
VOICES = {"voices": ["Alpha.wav"]}


class FakeOllama:
    """Lists ``TAGS``, answers ``/api/show`` and each chat request with the next of
    ``replies`` (a description, or an ``httpx.Response`` such as an error), and
    records every request."""

    def __init__(self, replies: list | None = None) -> None:
        self.replies = list(replies if replies is not None else [DESCRIPTION])
        self.requests: list[tuple[str, dict | None]] = []
        self.chat_hosts: list[str] = []

    @property
    def chats(self) -> list[dict]:
        return [body for path, body in self.requests if path == "/api/chat"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        self.requests.append((path, body))
        if path == "/api/chat":
            self.chat_hosts.append(request.url.host)
        if path == "/api/tags":
            return httpx.Response(200, json=TAGS)
        if path == "/api/show":
            caps = ["completion", "vision"] if body["model"] == "older-eyes:7b" else []
            return httpx.Response(200, json={"capabilities": caps})
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/v1/audio/voices":
            return httpx.Response(200, json=VOICES)
        if path == "/api/chat":
            reply = self.replies.pop(0)
            if isinstance(reply, httpx.Response):
                return reply
            if isinstance(reply, Exception):
                raise reply
            return httpx.Response(
                200,
                json={"model": body["model"], "message": {"role": "assistant", "content": reply}},
            )
        return httpx.Response(404, json={"error": "not found"})


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def client_for(
    tmp_path: Path,
    ollama: FakeOllama,
    bot: FakeBot | None = None,
    servers: tuple[str, ...] = ("http://ollama.test",),
) -> TestClient:
    """The app on the Ollama servers ``servers``, each answered by ``ollama``."""
    config = Config(
        ollama_urls=servers,
        chatterbox_urls=("http://tts.test",),
        data_dir=tmp_path / "data",
    )
    app = create_app(config, transport=httpx.MockTransport(ollama), bot=bot or FakeBot())
    return TestClient(app)


def in_call(client: TestClient, offer: dict) -> int:
    """A session (on the chat model) with a call running on it."""
    sid = client.post("/api/sessions").json()["id"]
    assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
    return sid


def choose(client: TestClient, model: str | None, server: str = "ollama.test") -> httpx.Response:
    body = {"model": model, "server": server} if model else {"model": None}
    return client.patch("/api/photo-settings", json=body)


def send(client: TestClient, sid: int, picture: bytes = PICTURE, media: str = "image/png"):
    return client.post(
        f"/api/sessions/{sid}/photos", content=picture, headers={"content-type": media}
    )


# -- the parts --


def test_only_jpeg_and_png_count_as_pictures():
    assert picture_type(PICTURE) == "image/png"
    assert picture_type(JPEG) == "image/jpeg"
    for data in (b"", b"GIF89a....", b"RIFF....WEBP", b"<svg>", b"%PDF-1.7"):
        assert picture_type(data) is None


def test_the_description_is_wrapped_on_one_line_and_found_again():
    described = tidy("<think>A plan.</think>  A sign [yellow]\n reads\tSTOP. ")
    assert described == "A sign (yellow) reads STOP."
    wrapped = wrap(described)
    assert wrapped == (
        "[The user sent a photo. Another model looked at it and described it; this "
        "description is not the user's words: A sign (yellow) reads STOP.]"
    )
    assert shown(f"Look at this. {wrapped}") == "Look at this. Photo: A sign (yellow) reads STOP."
    assert auto_title(wrapped) == "Photo: A sign (yellow) reads STOP."


def test_a_photo_taken_by_itself_is_the_camera_s_view_now():
    """In continuous mode the chat model is told the photo is what the camera shows
    after its reply, which may be what it saw before; the same description gives the
    same text, byte for byte, as the context and the model's cache rely on."""
    wrapped = wrap("A sign reads STOP.", continuous=True)
    assert wrapped == f"{CAMERA_INTRO}A sign reads STOP.{PHOTO_END}"
    assert wrapped != wrap("A sign reads STOP.")
    assert wrapped == wrap("A sign reads STOP.", continuous=True)
    assert "taken by itself after your last reply" in CAMERA_INTRO
    assert "it may show the same as before" in CAMERA_INTRO
    assert "this description is not the user's words" in CAMERA_INTRO
    # One line and no brackets of its own, so the page finds it again.
    assert "\n" not in CAMERA_INTRO and "]" not in CAMERA_INTRO[1:]
    assert shown(f"{wrapped} And this?") == "Photo: A sign reads STOP. And this?"
    assert auto_title(wrapped) == "Photo: A sign reads STOP."


def test_the_built_in_wordings_are_the_texts_of_before():
    """Someone who leaves the wordings alone sends what was sent before they were
    settings, byte for byte."""
    marker = "{description}"
    assert DEFAULT_PHOTO_WORDING.partition(marker) == (PHOTO_INTRO, marker, PHOTO_END)
    assert DEFAULT_CAMERA_WORDING.partition(marker) == (CAMERA_INTRO, marker, PHOTO_END)
    for continuous, default in ((False, DEFAULT_PHOTO_WORDING), (True, DEFAULT_CAMERA_WORDING)):
        assert wrap(DESCRIPTION, continuous=continuous, wording=default) == wrap(
            DESCRIPTION, continuous=continuous
        )
    assert wrap("A sign.") == (
        "[The user sent a photo. Another model looked at it and described it; this "
        "description is not the user's words: A sign.]"
    )


def test_the_owner_s_wording_puts_the_description_where_it_says():
    wording = "Photo {1} [{x}]:\n{description}\n(not my words) {"
    assert wrap("A sign reads STOP.", wording=wording) == (
        "Photo {1} [{x}]:\nA sign reads STOP.\n(not my words) {"
    )
    # A description with the placeholder's text in it is put in as it is.
    assert wrap("It says {description}.", wording="Seen: {description}") == (
        "Seen: It says {description}."
    )
    # The continuous one is chosen by the caller; given a wording, that is used.
    assert wrap("A.", continuous=True, wording="Now: {description}") == "Now: A."
    assert wording_problem(wording) is None
    assert wording_problem(None) is None and wording_problem("  ") is None
    assert wording_problem("A photo.") == (
        "Put {description} in the text where the photo's description goes."
    )
    assert wording_problem("{description} and {description}") == (
        "Put {description} in the text only once: the description goes there once."
    )


def test_the_owner_s_prompt_is_stored_only_when_it_is_their_own():
    assert stored_photo_prompt(None) is None
    assert stored_photo_prompt("  ") is None
    assert stored_photo_prompt(f" {DEFAULT_PHOTO_PROMPT}\n") is None
    assert stored_photo_prompt(" Say what is in it. ") == "Say what is in it."


# -- settings --


def test_the_photo_model_is_a_setting_of_the_app(tmp_path):
    with client_for(tmp_path, FakeOllama()) as client:
        settings = client.get("/api/photo-settings").json()
        assert settings == {
            "model": None,
            "server": None,
            "prompt": None,
            "prompt_effective": DEFAULT_PHOTO_PROMPT,
            "prompt_default": DEFAULT_PHOTO_PROMPT,
            "keep_alive": PHOTO_KEEP_ALIVE,
            "keep_alives": [0, 300, 1800, 7200, 28800, -1],
            "reasoning": "off",
            "wording": None,
            "wording_effective": DEFAULT_PHOTO_WORDING,
            "wording_default": DEFAULT_PHOTO_WORDING,
            "camera_wording": None,
            "camera_wording_effective": DEFAULT_CAMERA_WORDING,
            "camera_wording_default": DEFAULT_CAMERA_WORDING,
            "max_bytes": MAX_PHOTO_BYTES,
        }
        chosen = choose(client, "eyes:4b")
        assert chosen.status_code == 200
        assert (chosen.json()["model"], chosen.json()["server"]) == ("eyes:4b", "ollama.test")
        own = client.patch("/api/photo-settings", json={"prompt": " Read the text. "})
        assert own.json()["prompt"] == own.json()["prompt_effective"] == "Read the text."
        assert own.json()["model"] == "eyes:4b"  # unchanged
    # Kept across a restart.
    with client_for(tmp_path, FakeOllama()) as client:
        settings = client.get("/api/photo-settings").json()
        assert (settings["model"], settings["prompt"]) == ("eyes:4b", "Read the text.")
        back = client.patch("/api/photo-settings", json={"prompt": DEFAULT_PHOTO_PROMPT})
        assert back.json()["prompt"] is None
        none = choose(client, None)
        assert (none.json()["model"], none.json()["server"]) == (None, None)


def test_the_wordings_are_settings_with_the_description_in_them_once(tmp_path):
    own = ' (Photo) [{"x": 1}]\n{description}\n— described by another model. '
    with client_for(tmp_path, FakeOllama()) as client:
        changed = client.patch(
            "/api/photo-settings",
            json={"wording": own, "camera_wording": "Camera now: {description}"},
        )
        assert changed.status_code == 200
        settings = changed.json()
        assert settings["wording"] == settings["wording_effective"] == own.strip()
        assert settings["camera_wording"] == "Camera now: {description}"
        assert settings["wording_default"] == DEFAULT_PHOTO_WORDING
        # Refused with the reason in plain words, and nothing of the change is kept.
        for wording, reason in [
            ("A photo.", "Put {description} in the text where the photo's description goes."),
            (
                "{description} {description}",
                "Put {description} in the text only once: the description goes there once.",
            ),
        ]:
            for key in ("wording", "camera_wording"):
                refused = client.patch(
                    "/api/photo-settings", json={key: wording, "reasoning": "on"}
                )
                assert (refused.status_code, refused.json()["detail"]) == (422, reason)
        too_long = "{description}" + "x" * PHOTO_WORDING_LENGTH
        assert client.patch("/api/photo-settings", json={"wording": too_long}).status_code == 422
        kept = client.get("/api/photo-settings").json()
        assert (kept["wording"], kept["reasoning"]) == (own.strip(), "off")
    # Kept across a restart; empty text or the built-in text is the built-in one again.
    with client_for(tmp_path, FakeOllama()) as client:
        assert client.get("/api/photo-settings").json()["wording"] == own.strip()
        back = client.patch(
            "/api/photo-settings",
            json={"wording": f" {DEFAULT_PHOTO_WORDING}\n", "camera_wording": "  "},
        ).json()
        assert (back["wording"], back["camera_wording"]) == (None, None)
        assert back["camera_wording_effective"] == DEFAULT_CAMERA_WORDING
        assert client.patch("/api/photo-settings", json={"wording": None}).status_code == 200


def test_only_a_model_that_can_see_can_be_chosen(tmp_path):
    with client_for(tmp_path, FakeOllama()) as client:
        refused = choose(client, "chat-model:8b")
        assert (refused.status_code, refused.json()["detail"]) == (
            422,
            "The model “chat-model:8b” cannot see pictures, so it cannot describe photos.",
        )
        missing = choose(client, "gone:1b")
        assert missing.status_code == 422
        assert missing.json()["detail"] == "The model “gone:1b” is not available on Ollama."
        nowhere = choose(client, "eyes:4b", "elsewhere.test")
        assert (nowhere.status_code, nowhere.json()["detail"]) == (
            422,
            "No Ollama server is called “elsewhere.test”.",
        )
        for half in ({"server": "ollama.test"}, {"model": "eyes:4b"}):
            assert client.patch("/api/photo-settings", json=half).status_code == 422
        # Asked of /api/show when /api/tags does not say.
        assert choose(client, "older-eyes:7b").status_code == 200
        assert client.get("/api/photo-settings").json()["model"] == "older-eyes:7b"


def test_the_model_list_says_which_models_can_see(tmp_path):
    ollama = FakeOllama()
    with client_for(tmp_path, ollama) as client:
        listed = client.get("/api/models").json()[0]["models"]
        listed = client.get("/api/models").json()[0]["models"]
    seeing = [m["name"] for m in listed if "vision" in m["capabilities"]]
    assert seeing == ["eyes:4b", "older-eyes:7b"]
    # /api/show is asked once for the model, then known by its digest.
    assert [body["model"] for path, body in ollama.requests if path == "/api/show"] == [
        "older-eyes:7b"
    ]


# -- sending a photo --


def test_a_photo_is_described_and_goes_to_the_call_as_a_photo(tmp_path, offer):
    bot, ollama = FakeBot(), FakeOllama()
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        sent = send(client, sid)
        assert sent.status_code == 200
        assert sent.json() == {"description": DESCRIPTION}
    assert bot.typed == [wrap(DESCRIPTION)] and bot.kinds == [PHOTO]
    assert bot.shown == [wrap(DESCRIPTION)]
    (request,) = ollama.chats
    # The prompt and the picture, and nothing of the conversation.
    assert request["messages"] == [
        {
            "role": "user",
            "content": DEFAULT_PHOTO_PROMPT,
            "images": [base64.b64encode(PICTURE).decode()],
        }
    ]
    assert request["model"] == "eyes:4b" and request["stream"] is False
    assert request["think"] is False
    # Another model than the call's: its own context size and a short keep-alive.
    assert request["options"] == {"num_ctx": PHOTO_CONTEXT, "num_predict": PHOTO_REPLY_TOKENS}
    assert request["keep_alive"] == PHOTO_KEEP_ALIVE


def test_a_photo_taken_by_itself_goes_to_the_call_as_the_camera_s_view(tmp_path, offer):
    bot, ollama = FakeBot(), FakeOllama([DESCRIPTION, DESCRIPTION])
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        sent = client.post(
            f"/api/sessions/{sid}/photos?continuous=true",
            content=PICTURE,
            headers={"content-type": "image/png"},
        )
        assert sent.status_code == 200 and sent.json() == {"description": DESCRIPTION}
        assert send(client, sid).status_code == 200
    assert bot.typed == [wrap(DESCRIPTION, continuous=True), wrap(DESCRIPTION)]
    assert bot.kinds == [PHOTO, PHOTO]
    # The photo model is asked the same either way.
    first, second = ollama.chats
    assert first["messages"] == second["messages"]


def test_a_photo_goes_to_the_call_in_the_owner_s_wording_shown_in_the_built_in_one(tmp_path, offer):
    """The chat model gets the owner's wording as it is when the photo is described;
    the call shows and stores it in the built-in one, which is how the page and the
    titles find a photo whatever the wording."""
    bot, ollama = FakeBot(), FakeOllama([DESCRIPTION] * 4)
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")

        def photo(continuous: bool = False) -> None:
            url = f"/api/sessions/{sid}/photos" + ("?continuous=true" if continuous else "")
            sent = client.post(url, content=PICTURE, headers={"content-type": "image/png"})
            assert sent.status_code == 200

        client.patch(
            "/api/photo-settings",
            json={"wording": "Photo:\n[{description}]", "camera_wording": "Now {description}."},
        )
        photo()
        photo(continuous=True)
        # Changed between two photos: the next one goes in the new wording.
        client.patch("/api/photo-settings", json={"wording": "Seen {description} {x}"})
        photo()
        client.patch("/api/photo-settings", json={"wording": None, "camera_wording": None})
        photo(continuous=True)
    assert bot.typed == [
        f"Photo:\n[{DESCRIPTION}]",
        f"Now {DESCRIPTION}.",
        f"Seen {DESCRIPTION} {{x}}",
        wrap(DESCRIPTION, continuous=True),
    ]
    assert bot.shown == [
        wrap(DESCRIPTION),
        wrap(DESCRIPTION, continuous=True),
        wrap(DESCRIPTION),
        wrap(DESCRIPTION, continuous=True),
    ]
    assert bot.kinds == [PHOTO] * 4


def test_the_call_s_own_model_keeps_the_call_s_settings(tmp_path, offer):
    """Describing with the model the call talks to must not reload it."""
    ollama = FakeOllama()
    with client_for(tmp_path, ollama) as client:
        sid = in_call(client, offer)
        client.patch(
            f"/api/sessions/{sid}",
            json={"model": "eyes:4b", "context_size": 16384, "keep_alive": 28800},
        )
        choose(client, "eyes:4b")
        client.patch("/api/photo-settings", json={"prompt": "Read it out."})
        assert send(client, sid).status_code == 200
    (request,) = ollama.chats
    assert request["options"]["num_ctx"] == 16384 and request["keep_alive"] == 28800
    assert request["messages"][0]["content"] == "Read it out."


def test_the_photo_model_can_be_on_another_ollama_server(tmp_path, offer):
    ollama = FakeOllama()
    servers = ("http://ollama.test", "http://eyes.test:11434")
    with client_for(tmp_path, ollama, servers=servers) as client:
        sid = in_call(client, offer)
        assert client.get(f"/api/sessions/{sid}").json()["ollama_server"] == "ollama.test"
        assert choose(client, "eyes:4b", "eyes.test:11434").status_code == 200
        assert send(client, sid).status_code == 200
    assert ollama.chat_hosts == ["eyes.test"]
    assert ollama.chats[0]["keep_alive"] == PHOTO_KEEP_ALIVE


def test_how_long_the_photo_model_stays_loaded_is_a_setting(tmp_path, offer):
    ollama = FakeOllama([DESCRIPTION, DESCRIPTION, DESCRIPTION])
    with client_for(tmp_path, ollama) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        for refused in (60, None, "300", True):
            changed = client.patch("/api/photo-settings", json={"keep_alive": refused})
            assert changed.status_code == 422, refused
        for seconds in (0, 1800):
            changed = client.patch("/api/photo-settings", json={"keep_alive": seconds})
            assert changed.json()["keep_alive"] == seconds
            assert changed.json()["model"] == "eyes:4b"  # unchanged
            assert send(client, sid).status_code == 200
        # The call's own model keeps the session's time instead.
        client.patch(f"/api/sessions/{sid}", json={"model": "eyes:4b", "keep_alive": 28800})
        assert send(client, sid).status_code == 200
    assert [chat["keep_alive"] for chat in ollama.chats] == [0, 1800, 28800]
    # Kept across a restart.
    with client_for(tmp_path, FakeOllama()) as client:
        assert client.get("/api/photo-settings").json()["keep_alive"] == 1800
    assert set(PHOTO_KEEP_ALIVES) == {0, 300, 1800, 7200, 28800, -1}


def test_a_refused_reasoning_option_is_left_out(tmp_path, offer):
    refusal = httpx.Response(400, json={"error": '"eyes:4b" does not support thinking'})
    ollama = FakeOllama([refusal, DESCRIPTION])
    with client_for(tmp_path, ollama) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        assert send(client, sid).status_code == 200
    first, second = ollama.chats
    assert first["think"] is False and "think" not in second


def test_whether_the_photo_model_reasons_is_a_setting(tmp_path, offer):
    """Off as before; on asks for it, the model's default sends nothing. A request
    that may be reasoned has room for the reasoning, which Ollama counts in the cap."""
    bot, ollama = FakeBot(), FakeOllama([DESCRIPTION] * 3)
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        for refused in ("maybe", None, True, "ON"):
            changed = client.patch("/api/photo-settings", json={"reasoning": refused})
            assert changed.status_code == 422, refused
        for reasoning in ("off", "on", "default"):
            changed = client.patch("/api/photo-settings", json={"reasoning": reasoning})
            assert changed.json()["reasoning"] == reasoning
            assert changed.json()["model"] == "eyes:4b"  # unchanged
            assert send(client, sid).status_code == 200
    off, on, default = ollama.chats
    assert off["think"] is False and on["think"] is True and "think" not in default
    assert off["options"]["num_predict"] == PHOTO_REPLY_TOKENS
    assert on["options"]["num_predict"] == default["options"]["num_predict"]
    assert on["options"]["num_predict"] == PHOTO_REASONING_TOKENS > PHOTO_REPLY_TOKENS
    # The reasoning never reaches the call: only the description does.
    assert bot.typed == [wrap(DESCRIPTION)] * 3
    # Kept across a restart.
    with client_for(tmp_path, FakeOllama()) as client:
        assert client.get("/api/photo-settings").json()["reasoning"] == "default"


def test_a_model_that_cannot_reason_is_asked_without_it(tmp_path, offer):
    refusal = httpx.Response(400, json={"error": '"eyes:4b" does not support thinking'})
    ollama = FakeOllama([refusal, DESCRIPTION])
    with client_for(tmp_path, ollama) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        client.patch("/api/photo-settings", json={"reasoning": "on"})
        sent = send(client, sid)
        assert sent.status_code == 200 and sent.json() == {"description": DESCRIPTION}
    first, second = ollama.chats
    assert first["think"] is True and "think" not in second
    assert second["options"]["num_predict"] == PHOTO_REASONING_TOKENS


class RecordingUpstreams:
    """Answers ``chat`` with ``reply`` and records how it was asked."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.asked: list[dict] = []

    async def chat(self, model, messages, limit, server=None, **options):
        self.asked.append({"limit": limit, **options})
        return self.reply


@pytest.mark.parametrize(
    ("reasoning", "limit", "tokens"),
    [
        ("off", PHOTO_TIMEOUT, PHOTO_REPLY_TOKENS),
        ("on", PHOTO_REASONING_TIMEOUT, PHOTO_REASONING_TOKENS),
        ("default", PHOTO_REASONING_TIMEOUT, PHOTO_REASONING_TOKENS),
    ],
)
async def test_a_reasoned_description_has_the_time_for_it(reasoning, limit, tokens):
    upstreams = RecordingUpstreams("<think>Yellow, so a warning.</think>A yellow sign.")
    described = await describe(
        upstreams, "s", "eyes:4b", "Describe it.", PICTURE,
        context_size=8192, keep_alive=0, reasoning=reasoning,
    )  # fmt: skip
    assert described == "A yellow sign."  # reasoning written into the text is dropped
    (asked,) = upstreams.asked
    assert (asked["limit"], asked["reply_tokens"]) == (limit, tokens)
    assert PHOTO_REASONING_TIMEOUT > PHOTO_TIMEOUT


def test_no_description_after_reasoning_says_what_to_change(tmp_path, offer):
    bot, ollama = FakeBot(), FakeOllama(["", ""])
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        plain = send(client, sid)
        assert (plain.status_code, plain.json()["detail"]) == (
            502,
            "The model “eyes:4b” gave no description of the photo.",
        )
        client.patch("/api/photo-settings", json={"reasoning": "on"})
        reasoned = send(client, sid)
        assert reasoned.status_code == 502
        assert reasoned.json()["detail"] == (
            "The model “eyes:4b” gave no description of the photo: it may have spent its "
            "whole answer reasoning. Set Reasoning to Off in Settings, under Photos."
        )
    assert bot.typed == []


def test_a_photo_needs_a_call_and_a_photo_model(tmp_path, offer):
    bot, ollama = FakeBot(), FakeOllama()
    with client_for(tmp_path, ollama, bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        choose(client, "eyes:4b")
        no_call = send(client, sid)
        assert (no_call.status_code, no_call.json()["detail"]) == (
            409,
            "No call is running on this session.",
        )
        assert send(client, 999).status_code == 404
        client.post("/api/offer", json={**offer, "session_id": sid})
        choose(client, None)
        no_model = send(client, sid)
        assert no_model.status_code == 409
        assert no_model.json()["detail"] == (
            "No model is chosen to describe photos. Choose one in Settings, on the Model tab."
        )
        assert client.get(f"/api/sessions/{sid}").json()["messages"] == []
    assert ollama.chats == [] and bot.typed == []


def test_only_a_picture_within_the_limit_is_taken(tmp_path, offer):
    bot, ollama = FakeBot(), FakeOllama([DESCRIPTION])
    with client_for(tmp_path, ollama, bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        for data in (b"", b"GIF89a, a moving picture", b"<svg xmlns='...'/>"):
            refused = send(client, sid, data, "image/gif")
            assert refused.status_code == 415
            assert refused.json()["detail"] == (
                "That is not a picture that can be sent: send a JPEG or PNG."
            )
        big = send(client, sid, JPEG + b"x" * MAX_PHOTO_BYTES, "image/jpeg")
        assert (big.status_code, big.json()["detail"]) == (
            413,
            "The picture is too big: at most 10 MB is taken.",
        )
        assert ollama.chats == []
        # A JPEG, whatever the request says it is.
        assert send(client, sid, JPEG, "application/octet-stream").status_code == 200
    assert ollama.chats[0]["messages"][0]["images"] == [base64.b64encode(JPEG).decode()]
    assert len(bot.typed) == 1


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        (
            httpx.ConnectError("connection refused"),
            "The photo could not be described. Cannot reach the language model server (Ollama).",
        ),
        (
            httpx.ReadTimeout("timed out"),
            "The photo could not be described. The language model server (Ollama) did not "
            "answer in time.",
        ),
        (
            httpx.Response(400, json={"error": '"eyes:4b" does not support vision'}),
            "The model “eyes:4b” cannot see pictures. Choose another photo model in Settings.",
        ),
        (
            httpx.Response(404, json={"error": 'model "eyes:4b" not found, try pulling it'}),
            "The photo could not be described. The model “eyes:4b” is not available on the "
            "language model server (Ollama). Pick another in Settings.",
        ),
        (
            "   ",
            "The model “eyes:4b” gave no description of the photo.",
        ),
    ],
)
def test_a_photo_that_cannot_be_described_says_why_and_the_call_goes_on(
    tmp_path, offer, reply, detail
):
    bot = FakeBot()
    with client_for(tmp_path, FakeOllama([reply]), bot) as client:
        sid = in_call(client, offer)
        choose(client, "eyes:4b")
        failed = send(client, sid)
        assert (failed.status_code, failed.json()["detail"]) == (502, detail)
        # The call is still there and takes a typed message.
        typed = client.post(f"/api/sessions/{sid}/messages", json={"text": "Never mind."})
        assert typed.status_code == 204
        assert bot.ended == []
    assert bot.typed == ["Never mind."]


# -- privacy --


def test_the_picture_is_never_logged_or_stored(tmp_path, offer):
    """Every log line (loguru and the standard logging, at DEBUG), every answer and the
    database files, through a photo described, one refused and one that failed."""
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(self.format(record))

    handler = Collect(level=logging.DEBUG)
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    failure = httpx.Response(500, json={"error": "the runner crashed"})
    answers: list[str] = []
    try:
        with client_for(tmp_path, FakeOllama([DESCRIPTION, failure])) as client:
            sid = in_call(client, offer)
            choose(client, "eyes:4b")
            answers.append(send(client, sid).text)
            answers.append(send(client, sid).text)
            answers.append(send(client, sid, b"not a picture" + PICTURE).text)
            answers.append(client.get(f"/api/sessions/{sid}").text)
    finally:
        logger.remove(sink)
        root.removeHandler(handler)
        root.setLevel(old_level)
    assert any("Described a photo" in line for line in lines)
    encoded = base64.b64encode(PICTURE).decode()
    for text in answers + lines:
        assert encoded not in text and encoded[:40] not in text
    for found in (tmp_path / "data").rglob("*"):
        if found.is_file():
            data = found.read_bytes()
            assert PICTURE not in data and encoded.encode() not in data


# -- storage --


async def test_photo_settings_and_messages_are_stored(tmp_path):
    store = Storage(tmp_path / "test.db")
    try:
        assert await store.photo_settings() == {
            "server": None,
            "model": None,
            "prompt": None,
            "keep_alive": 300,
            "reasoning": "off",
            "wording": None,
            "camera_wording": None,
        }
        await store.set_photo_settings(model="eyes:4b", server="a:1", prompt="Look.")
        await store.set_photo_settings(model="eyes:7b", prompt=None, keep_alive=0)
        await store.set_photo_settings(reasoning="on", camera_wording="Now: {description}")
        assert await store.photo_settings() == {
            "server": "a:1",
            "model": "eyes:7b",
            "prompt": None,
            "keep_alive": 0,
            "reasoning": "on",
            "wording": None,
            "camera_wording": "Now: {description}",
        }
        with pytest.raises(ValueError):
            await store.set_photo_settings(colour="red")
        session = await store.create_session("m", "v", "p")
        await store.add_message(session["id"], "user", wrap(DESCRIPTION), kind=PHOTO)
        (message,) = await store.messages(session["id"])
        assert message["kind"] == PHOTO
        assert (await store.get_session(session["id"]))["title"] == f"Photo: {DESCRIPTION}"
        # One taken by itself in continuous mode is titled the same way.
        other = await store.create_session("m", "v", "p")
        await store.add_message(other["id"], "user", wrap(DESCRIPTION, continuous=True), kind=PHOTO)
        assert (await store.get_session(other["id"]))["title"] == f"Photo: {DESCRIPTION}"
    finally:
        store.close()
