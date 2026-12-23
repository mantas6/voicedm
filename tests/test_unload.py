"""How long Ollama keeps a session's model loaded, unloading the model a session
leaves, and unloading every model on request."""

import json

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import Config
from voicedm.upstream import Upstreams, ollama_body

SERVERS = Config(
    ollama_urls=("http://gpu.test:11434", "http://cpu.test:11434", "http://down.test:11434"),
    chatterbox_urls=("http://tts.test",),
)
MODELS = {"gpu.test": ["big:70b", "shared:8b"], "cpu.test": ["shared:8b", "small:1b"]}
GPU, CPU = "gpu.test:11434", "cpu.test:11434"


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


class FakeOllamas:
    """Two Ollama servers with models (a third is down) and Chatterbox. Records each
    unload, with how many settings changes the bot had by then; ``loaded`` is what
    each server has in memory, and ``refuse`` makes unloads there fail."""

    def __init__(self, bot: FakeBot, loaded: dict[str, list[str]] | None = None) -> None:
        self.bot = bot
        self.loaded = loaded or {}
        self.refuse: set[str] = set()
        self.unloads: list[tuple[str, str, int]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        host, path = request.url.host, request.url.path
        if host == "down.test":
            raise httpx.ConnectError("connection refused", request=request)
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in MODELS[host]]})
        if path == "/api/ps":
            models = [{"name": n, "model": n} for n in self.loaded.get(host, [])]
            return httpx.Response(200, json={"models": models})
        if path == "/api/generate":
            body = json.loads(request.content)
            assert body == {"model": body["model"], "keep_alive": 0, "stream": False}
            if body["model"] in self.refuse:
                return httpx.Response(500, json={"error": "something broke"})
            self.unloads.append((host, body["model"], len(self.bot.settings_changes)))
            if body["model"] in self.loaded.get(host, []):
                self.loaded[host].remove(body["model"])
            return httpx.Response(200, json={"model": body["model"], "done_reason": "unload"})
        return fake_upstreams(request)


def client_for(
    loaded: dict[str, list[str]] | None = None,
) -> tuple[TestClient, FakeBot, FakeOllamas]:
    bot = FakeBot()
    ollamas = FakeOllamas(bot, loaded)
    app = create_app(SERVERS, transport=httpx.MockTransport(ollamas), bot=bot)
    return TestClient(app), bot, ollamas


def new_session(client: TestClient, **settings) -> int:
    sid = client.post("/api/sessions").json()["id"]
    if settings:
        assert client.patch(f"/api/sessions/{sid}", json=settings).status_code == 200
    return sid


# -- the request bodies --


def test_every_model_request_carries_the_context_size_and_keep_alive_together():
    assert ollama_body("m", 8192, 7200, think=None, stream=False) == {
        "model": "m",
        "stream": False,
        "keep_alive": 7200,
        "options": {"num_ctx": 8192},
    }


async def test_an_unload_asks_for_no_time_and_sends_no_context_size():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"done_reason": "unload"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        ups = Upstreams({GPU: "http://gpu.test:11434"}, {"tts.test": "http://tts.test"}, http)
        assert await ups.release("m:1b", GPU) is True
    assert seen == [
        ("gpu.test", "/api/generate", {"model": "m:1b", "keep_alive": 0, "stream": False})
    ]


async def test_a_failed_release_is_only_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        ups = Upstreams({GPU: "http://gpu.test:11434"}, {"tts.test": "http://tts.test"}, http)
        assert await ups.release("m:1b", GPU) is False


# -- the setting --


def test_sessions_keep_their_model_loaded_for_two_hours_by_default_and_copy_the_time():
    client, _, _ = client_for()
    with client:
        first = client.post("/api/sessions").json()
        assert first["keep_alive"] == 7200
        client.patch(f"/api/sessions/{first['id']}", json={"keep_alive": -1})
        assert client.post("/api/sessions").json()["keep_alive"] == -1
        client.patch(f"/api/sessions/{first['id']}", json={"keep_alive": 300})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["keep_alive"] == 300


@pytest.mark.parametrize("seconds", [300, 1800, 7200, 28800, -1])
def test_patch_takes_each_offered_keep_alive_time(seconds):
    client, _, _ = client_for()
    with client:
        sid = new_session(client)
        response = client.patch(f"/api/sessions/{sid}", json={"keep_alive": seconds})
        assert response.status_code == 200
        assert client.get(f"/api/sessions/{sid}").json()["keep_alive"] == seconds


@pytest.mark.parametrize("seconds", [None, 0, 60, 3600, -2, "7200", 7200.0, True, "2h"])
def test_patch_rejects_any_other_keep_alive_time(seconds):
    client, _, _ = client_for()
    with client:
        sid = new_session(client)
        response = client.patch(f"/api/sessions/{sid}", json={"keep_alive": seconds})
        assert response.status_code == 422, seconds
        assert client.get(f"/api/sessions/{sid}").json()["keep_alive"] == 7200


def test_a_keep_alive_time_changed_mid_call_goes_to_the_call(offer):
    client, bot, ollamas = client_for()
    with client:
        sid = new_session(client)
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"keep_alive": 28800})
    assert bot.settings_changes == [{"keep_alive": 28800}]
    assert ollamas.unloads == []


# -- unloading the model a session leaves --


def test_a_new_model_unloads_the_old_one_on_its_server():
    client, _, ollamas = client_for()
    with client:
        sid = new_session(client)  # big:70b on the first server
        client.patch(f"/api/sessions/{sid}", json={"model": "small:1b", "ollama_server": CPU})
        # The same model on another server leaves the first one.
        client.patch(f"/api/sessions/{sid}", json={"model": "shared:8b", "ollama_server": CPU})
        client.patch(f"/api/sessions/{sid}", json={"ollama_server": GPU})
    assert [(host, model) for host, model, _ in ollamas.unloads] == [
        ("gpu.test", "big:70b"),
        ("cpu.test", "small:1b"),
        ("cpu.test", "shared:8b"),
    ]


def test_settings_that_keep_the_model_where_it_is_unload_nothing():
    client, _, ollamas = client_for()
    with client:
        sid = new_session(client)
        for change in (
            {"context_size": 8192},
            {"keep_alive": 300},
            {"voice": "Beta.wav"},
            {"system_prompt": "Be brief."},
            {"model": "big:70b", "ollama_server": GPU},  # the same again
            {"ollama_server": GPU},
        ):
            assert client.patch(f"/api/sessions/{sid}", json=change).status_code == 200
    assert ollamas.unloads == []


def test_mid_call_the_old_model_is_unloaded_before_the_call_loads_the_new_one(offer):
    client, bot, ollamas = client_for()
    with client:
        sid = new_session(client)
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"model": "small:1b", "ollama_server": CPU})
    # No settings change had reached the call (which warms the new model up) yet.
    assert ollamas.unloads == [("gpu.test", "big:70b", 0)]
    assert bot.settings_changes == [{"model": "small:1b", "ollama_server": CPU}]


def test_a_model_another_call_uses_on_that_server_stays_loaded(offer):
    client, _, ollamas = client_for()
    with client:
        calling = new_session(client)  # big:70b on the first server
        other = new_session(client)  # a copy: the same model there
        assert client.post("/api/offer", json={**offer, "session_id": calling}).status_code == 200
        client.patch(f"/api/sessions/{other}", json={"model": "shared:8b", "ollama_server": GPU})
        assert ollamas.unloads == []
        # A model the call does not use is unloaded as usual, also the same model on
        # another server.
        client.patch(f"/api/sessions/{other}", json={"model": "small:1b", "ollama_server": CPU})
        assert [(h, m) for h, m, _ in ollamas.unloads] == [("gpu.test", "shared:8b")]
        client.patch(f"/api/sessions/{calling}", json={"model": "shared:8b", "ollama_server": CPU})
        client.patch(f"/api/sessions/{other}", json={"model": "shared:8b", "ollama_server": GPU})
        client.patch(f"/api/sessions/{other}", json={"ollama_server": CPU})
        client.patch(f"/api/sessions/{other}", json={"model": "big:70b", "ollama_server": GPU})
    assert [(h, m) for h, m, _ in ollamas.unloads] == [
        ("gpu.test", "shared:8b"),
        ("gpu.test", "big:70b"),  # the call left it
        ("cpu.test", "small:1b"),
        ("gpu.test", "shared:8b"),  # the call uses it on the other server only
        # Left where the call uses it: kept.
    ]


def test_a_failed_unload_does_not_stop_the_switch(offer):
    client, bot, ollamas = client_for()
    ollamas.refuse.add("big:70b")
    with client:
        sid = new_session(client)
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        response = client.patch(
            f"/api/sessions/{sid}", json={"model": "small:1b", "ollama_server": CPU}
        )
        assert response.status_code == 200
        assert (response.json()["model"], response.json()["ollama_server"]) == ("small:1b", CPU)
        # A server that cannot be reached either.
        client.patch(
            f"/api/sessions/{sid}", json={"model": "x:1b", "ollama_server": "down.test:11434"}
        )
        moved = client.patch(
            f"/api/sessions/{sid}", json={"model": "shared:8b", "ollama_server": CPU}
        )
        assert moved.status_code == 200
    assert bot.settings_changes[0] == {"model": "small:1b", "ollama_server": CPU}
    assert len(bot.settings_changes) == 3


# -- unloading every model --


def test_unload_all_empties_every_server_and_says_what_went():
    loaded = {"gpu.test": ["big:70b", "other-program:3b"], "cpu.test": []}
    client, _, ollamas = client_for(loaded)
    with client:
        response = client.post("/api/models/unload")
    assert response.status_code == 200
    assert response.json() == [
        {"server": GPU, "unloaded": ["big:70b", "other-program:3b"], "error": None},
        {"server": CPU, "unloaded": [], "error": None},
        {
            "server": "down.test:11434",
            "unloaded": [],
            "error": "Cannot reach the language model server (Ollama) at down.test:11434.",
        },
    ]
    assert loaded == {"gpu.test": [], "cpu.test": []}


def test_unload_all_goes_on_past_a_model_that_will_not_unload(offer):
    loaded = {"gpu.test": ["big:70b", "shared:8b"], "cpu.test": ["small:1b"]}
    client, bot, ollamas = client_for(loaded)
    ollamas.refuse.add("big:70b")
    with client:
        sid = new_session(client)
        # Allowed during a call: the call loads its model again for its next reply.
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        results = client.post("/api/models/unload").json()
    assert results[0]["unloaded"] == ["shared:8b"]
    assert "HTTP 500" in results[0]["error"] and "something broke" in results[0]["error"]
    assert results[1] == {"server": CPU, "unloaded": ["small:1b"], "error": None}
    assert bot.settings_changes == []
