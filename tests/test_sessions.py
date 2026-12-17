from dataclasses import replace

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import DEFAULT_SYSTEM_PROMPT, Config

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_url="http://tts.test")


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def client_for(handler=fake_upstreams) -> TestClient:
    return TestClient(create_app(CONFIG, transport=httpx.MockTransport(handler), bot=FakeBot()))


def test_first_session_uses_first_model_voice_and_default_prompt():
    with client_for() as client:
        assert client.get("/api/sessions").json() == []
        response = client.post("/api/sessions")
    assert response.status_code == 201
    session = response.json()
    assert session["model"] == "first-model:latest"
    assert session["voice"] == "Alpha.wav"
    assert session["system_prompt"] == DEFAULT_SYSTEM_PROMPT
    assert session["context_size"] == 4096
    assert session["title"] is None
    assert session["messages"] == []
    assert session["in_call"] is False


def test_first_session_without_upstreams_is_unavailable():
    with client_for(lambda request: httpx.Response(503)) as client:
        assert client.post("/api/sessions").status_code == 503


def test_new_session_copies_the_latest_session_settings():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        client.patch(
            f"/api/sessions/{first['id']}",
            json={
                "model": "second-model:7b",
                "voice": "Beta.wav",
                "system_prompt": "Be terse.",
                "expressions": True,
                "context_size": 16384,
            },
        )
        second = client.post("/api/sessions").json()
    assert first["expressions"] is False  # off until switched on
    assert second["id"] != first["id"]
    assert (second["model"], second["voice"], second["system_prompt"]) == (
        "second-model:7b",
        "Beta.wav",
        "Be terse.",
    )
    assert second["expressions"] is True
    assert second["context_size"] == 16384


def test_new_session_copies_a_named_session():
    with client_for() as client:
        a = client.post("/api/sessions").json()
        client.patch(f"/api/sessions/{a['id']}", json={"system_prompt": "A"})
        b = client.post("/api/sessions").json()
        client.patch(f"/api/sessions/{b['id']}", json={"system_prompt": "B"})
        client.patch(f"/api/sessions/{a['id']}", json={"context_size": 8192})
        c = client.post("/api/sessions", json={"copy_from": a["id"]}).json()
        assert (c["system_prompt"], c["context_size"]) == ("A", 8192)
        assert client.post("/api/sessions", json={"copy_from": 999}).status_code == 404
        assert client.post("/api/sessions", json={"nope": 1}).status_code == 422
        # Nothing was deleted along the way.
        assert len(client.get("/api/sessions").json()) == 3


def test_get_session_with_messages():
    with client_for() as client:
        session = client.post("/api/sessions").json()
        store = client.app.state.store
        client.portal.call(store.add_message, session["id"], "user", "Hello there")
        client.portal.call(
            lambda: store.add_message(
                session["id"], "assistant", "Hi", model="first-model:latest", interrupted=True
            )
        )
        body = client.get(f"/api/sessions/{session['id']}").json()
        listed = client.get("/api/sessions").json()
    assert body["title"] == listed[0]["title"] == "Hi"  # the last message
    assert [(m["role"], m["content"], m["model"], m["interrupted"]) for m in body["messages"]] == [
        ("user", "Hello there", None, False),
        ("assistant", "Hi", "first-model:latest", True),
    ]
    assert listed[0]["message_count"] == 2
    assert "messages" not in listed[0]
    assert (body["summary"], body["summary_upto"]) == ("", None)


def test_get_session_shows_the_summary():
    with client_for() as client:
        session = client.post("/api/sessions").json()
        store = client.app.state.store
        first = client.portal.call(store.add_message, session["id"], "user", "My name is Sam")
        client.portal.call(store.set_summary, session["id"], "The user is Sam.", first["id"])
        body = client.get(f"/api/sessions/{session['id']}").json()
    assert (body["summary"], body["summary_upto"]) == ("The user is Sam.", first["id"])
    assert [m["content"] for m in body["messages"]] == ["My name is Sam"]  # still listed


def test_unknown_session_is_not_found():
    with client_for() as client:
        assert client.get("/api/sessions/7").status_code == 404
        assert client.patch("/api/sessions/7", json={"model": "x"}).status_code == 404


def test_patch_changes_fields_and_keeps_others():
    with client_for() as client:
        session = client.post("/api/sessions").json()
        response = client.patch(
            f"/api/sessions/{session['id']}", json={"voice": "Beta.wav", "system_prompt": ""}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["voice"] == "Beta.wav"
        assert body["system_prompt"] == ""  # empty is a real value, not "use the default"
        assert body["model"] == session["model"]
        assert client.get(f"/api/sessions/{session['id']}").json()["system_prompt"] == ""


def test_patch_switches_expressions():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        on = client.patch(f"/api/sessions/{sid}", json={"expressions": True})
        assert on.status_code == 200
        assert on.json()["expressions"] is True
        assert client.get(f"/api/sessions/{sid}").json()["expressions"] is True
        assert [s["expressions"] for s in client.get("/api/sessions").json()] == [True]
        off = client.patch(f"/api/sessions/{sid}", json={"expressions": False})
        assert off.json()["expressions"] is False


@pytest.mark.parametrize("size", [4096, 8192, 16384, 32768, 65536, 131072])
def test_patch_takes_each_offered_context_size(size):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"context_size": size})
        assert response.status_code == 200
        assert response.json()["context_size"] == size
        assert client.get(f"/api/sessions/{sid}").json()["context_size"] == size


@pytest.mark.parametrize("size", [None, 0, 4095, 5000, 262144, -4096, "8192", 8192.0, True])
def test_patch_rejects_any_other_context_size(size):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"context_size": size})
        assert response.status_code == 422, size
        assert client.get(f"/api/sessions/{sid}").json()["context_size"] == 4096


def test_patch_rejects_bad_fields():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        for body in (
            {"model": ""},
            {"voice": ""},
            {"model": None},
            {"system_prompt": None},
            {"summary": "x"},
            {"model": 3},
            {"title": "x"},  # the title is the last message, not a setting
            {"expressions": None},
            {"expressions": "yes"},
            {"expressions": 1},
        ):
            assert client.patch(f"/api/sessions/{sid}", json=body).status_code == 422, body


def test_sessions_cannot_be_deleted_through_the_api():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.delete(f"/api/sessions/{sid}").status_code == 405
        assert client.get(f"/api/sessions/{sid}").status_code == 200


# -- several Ollama servers --

SERVERS = Config(
    ollama_urls=("http://gpu.test:11434", "http://cpu.test:11434", "http://down.test:11434"),
    chatterbox_url="http://tts.test",
)
MODELS = {"gpu.test": ["big:70b", "shared:8b"], "cpu.test": ["shared:8b", "small:1b"]}


def several_servers(request: httpx.Request) -> httpx.Response:
    """``SERVERS``: two Ollama servers with models, a third that is down, and voices."""
    if request.url.host == "down.test":
        raise httpx.ConnectError("connection refused", request=request)
    if request.url.path == "/api/tags":
        names = MODELS[request.url.host]
        return httpx.Response(200, json={"models": [{"name": n} for n in names]})
    return fake_upstreams(request)


def servers_client(bot: FakeBot | None = None, config: Config = SERVERS) -> TestClient:
    app = create_app(config, transport=httpx.MockTransport(several_servers), bot=bot or FakeBot())
    return TestClient(app)


def test_first_session_is_on_the_first_server_that_answers():
    with servers_client() as client:
        session = client.post("/api/sessions").json()
    assert (session["model"], session["llm_server"]) == ("big:70b", "gpu.test:11434")


def test_first_session_takes_the_default_model_on_the_server_that_has_it():
    config = replace(SERVERS, default_model="small:1b")
    with servers_client(config=config) as client:
        session = client.post("/api/sessions").json()
    assert (session["model"], session["llm_server"]) == ("small:1b", "cpu.test:11434")


def test_single_server_sessions_store_it():
    with client_for() as client:
        assert client.post("/api/sessions").json()["llm_server"] == "ollama.test"


def test_patch_takes_the_server_with_the_model_and_new_sessions_copy_it():
    with servers_client() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(
            f"/api/sessions/{sid}", json={"model": "shared:8b", "llm_server": "cpu.test:11434"}
        )
        assert response.status_code == 200, response.text
        assert (response.json()["model"], response.json()["llm_server"]) == (
            "shared:8b",
            "cpu.test:11434",
        )
        copy = client.post("/api/sessions", json={"copy_from": sid}).json()
    assert (copy["model"], copy["llm_server"]) == ("shared:8b", "cpu.test:11434")


def test_patch_checks_the_model_on_the_server_sent_with_it():
    with servers_client() as client:
        sid = client.post("/api/sessions").json()["id"]

        def patch(body: dict):
            return client.patch(f"/api/sessions/{sid}", json=body)

        wrong = patch({"model": "small:1b", "llm_server": "gpu.test:11434"})
        assert wrong.status_code == 422
        assert wrong.json()["detail"] == "The model “small:1b” is not available on gpu.test:11434."
        unknown = patch({"model": "small:1b", "llm_server": "other.test:11434"})
        assert unknown.status_code == 422
        assert "No Ollama server is called “other.test:11434”" in unknown.json()["detail"]
        assert patch({"model": "small:1b", "llm_server": None}).status_code == 422
        # A server that cannot be asked does not block the change.
        assert patch({"model": "small:1b", "llm_server": "down.test:11434"}).status_code == 200
        # A server alone moves the session's model there, if that server has it.
        assert patch({"model": "shared:8b", "llm_server": "gpu.test:11434"}).status_code == 200
        moved = patch({"llm_server": "cpu.test:11434"})
        assert moved.status_code == 200
        assert (moved.json()["model"], moved.json()["llm_server"]) == (
            "shared:8b",
            "cpu.test:11434",
        )
        # A model alone is looked for on every server, and found when it is used.
        alone = patch({"model": "small:1b"})
        assert (alone.status_code, alone.json()["llm_server"]) == (200, None)


def test_a_model_picked_mid_call_goes_to_the_call_with_its_server(offer):
    bot = FakeBot()
    with servers_client(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(
            f"/api/sessions/{sid}", json={"model": "small:1b", "llm_server": "cpu.test:11434"}
        )
        # Without a server, the call gets the one the model is found on.
        client.patch(f"/api/sessions/{sid}", json={"model": "big:70b"})
        client.patch(f"/api/sessions/{sid}", json={"voice": "Beta.wav"})
        client.patch(f"/api/sessions/{sid}", json={"context_size": 8192})
    assert bot.settings_changes == [
        {"model": "small:1b", "llm_server": "cpu.test:11434"},
        {"model": "big:70b", "llm_server": "gpu.test:11434"},
        {"voice": "Beta.wav"},
        {"context_size": 8192},
    ]


# -- messages typed during a call --


def test_a_typed_message_goes_to_the_call_on_the_session(offer):
    bot = FakeBot()
    with TestClient(
        create_app(CONFIG, transport=httpx.MockTransport(fake_upstreams), bot=bot)
    ) as client:
        sid = client.post("/api/sessions").json()["id"]
        other = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        sent = client.post(f"/api/sessions/{sid}/messages", json={"text": "  Hello there\n"})
        assert sent.status_code == 204
        # Another session has no call to take it.
        elsewhere = client.post(f"/api/sessions/{other}/messages", json={"text": "Hi"})
        assert (elsewhere.status_code, elsewhere.json()["detail"]) == (
            409,
            "No call is running on this session.",
        )
    assert bot.typed == ["Hello there"]


@pytest.mark.parametrize("text", ["", "  \n ", "x" * 2001, None, 5])
def test_a_typed_message_must_have_text_within_the_limit(offer, text):
    bot = FakeBot()
    with TestClient(
        create_app(CONFIG, transport=httpx.MockTransport(fake_upstreams), bot=bot)
    ) as client:
        sid = client.post("/api/sessions").json()["id"]
        client.post("/api/offer", json={**offer, "session_id": sid})
        response = client.post(f"/api/sessions/{sid}/messages", json={"text": text})
        assert response.status_code == 422
        longest = client.post(f"/api/sessions/{sid}/messages", json={"text": "x" * 2000})
        assert longest.status_code == 204
    assert bot.typed == ["x" * 2000]


def test_a_typed_message_needs_a_call():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.post(f"/api/sessions/{sid}/messages", json={"text": "Hi"})
        assert response.status_code == 409
        assert client.post("/api/sessions/999/messages", json={"text": "Hi"}).status_code == 404
        assert client.get(f"/api/sessions/{sid}").json()["messages"] == []


def test_the_fastest_provider_is_preferred_until_turned_off_and_copied():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["fast_provider"] is True
        sid = first["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"fast_provider": False})
        assert response.status_code == 200 and response.json()["fast_provider"] is False
        assert client.post("/api/sessions").json()["fast_provider"] is False
        for wrong in (None, "no", 0):
            response = client.patch(f"/api/sessions/{sid}", json={"fast_provider": wrong})
            assert response.status_code == 422, wrong
