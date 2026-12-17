"""OpenRouter through voicedm's own API, against the fake OpenRouter: the key pasted
into the page (stored, checked, removed), the ``openrouter`` server coming and going
with it, and the key never showing anywhere but in the requests to OpenRouter."""

import logging
from pathlib import Path

import httpx
import pytest
from fakes import (
    BATCH,
    FREE,
    LEVELS,
    MANDATORY,
    MUSIC,
    OPENROUTER_KEY,
    OPENROUTER_MODELS,
    PLAIN,
    FakeBot,
    FakeOpenRouter,
    fake_upstreams,
    make_offer,
    or_error,
)
from fastapi.testclient import TestClient
from loguru import logger

from voicedm.app import create_app
from voicedm.config import Config
from voicedm.openrouter import parse_catalogue

URL = "http://openrouter.test/api/v1"
CATALOGUE = parse_catalogue(OPENROUTER_MODELS)


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def config_for(tmp_path: Path, **changes) -> Config:
    settings = {
        "ollama_urls": ("http://ollama.test",),
        "chatterbox_url": "http://tts.test",
        "data_dir": tmp_path / "data",
        "openrouter_url": URL,
        "openrouter_models": (PLAIN,),
        **changes,
    }
    return Config(**settings)


def client_for(
    tmp_path: Path, fake: FakeOpenRouter, bot: FakeBot | None = None, **changes
) -> TestClient:
    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.host == "openrouter.test":
            return await fake(request)
        return fake_upstreams(request)

    app = create_app(
        config_for(tmp_path, **changes), transport=httpx.MockTransport(route), bot=bot or FakeBot()
    )
    return TestClient(app)


def servers(client: TestClient) -> list[str]:
    return [entry["server"] for entry in client.get("/api/models").json()]


def test_a_key_pasted_in_is_checked_stored_and_offers_openrouter(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        assert client.get("/api/openrouter/key").json() == {
            "set": False,
            "hint": None,
            "check": None,
        }
        assert servers(client) == ["ollama.test"]
        assert client.get("/api/health").json()["llm_servers"] == {"ollama.test": True}
        assert fake.requests == []

        response = client.put("/api/openrouter/key", json={"key": f"  {OPENROUTER_KEY}\n"})
        assert response.status_code == 200
        assert response.json() == {
            "set": True,
            "hint": "…hown",
            "check": {
                "checked": True,
                "valid": True,
                "error": None,
                "limit": 20.0,
                "limit_remaining": 17.5,
                "limit_reset": "monthly",
                "usage": 2.5,
                "is_free_tier": False,
                "expires_at": "2027-06-30T00:00:00Z",
            },
        }
        assert [(r["path"], r["key"]) for r in fake.requests] == [("/api/v1/key", True)]
        stored = tmp_path / "data" / "openrouter-key"
        assert stored.read_text().strip() == OPENROUTER_KEY
        assert stored.stat().st_mode & 0o777 == 0o600

        # The server is there at once, with the configured model saved on first start.
        assert servers(client) == ["ollama.test", "openrouter"]
        listing = client.get("/api/models").json()[1]
        assert [m["name"] for m in listing["models"]] == [PLAIN]
        health = client.get("/api/health").json()
        assert health["llm_servers"] == {"ollama.test": True, "openrouter": True}
        assert health["openrouter_key"] is True
        assert len(fake.requests) == 1  # listing and health asked OpenRouter nothing

        # Only a person's asking checks it again.
        assert client.get("/api/openrouter/key").json()["check"] is None
        assert len(fake.requests) == 1
        check = client.get("/api/openrouter/key?check=true").json()["check"]
        assert check["valid"] and check["limit_remaining"] == 17.5
        assert len(fake.requests) == 2


def test_the_key_is_there_after_a_restart_and_goes_when_removed(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
    with client_for(tmp_path, fake) as client:
        assert client.get("/api/openrouter/key").json()["set"] is True
        assert "openrouter" in servers(client)
        assert client.delete("/api/openrouter/key").status_code == 204
        assert client.get("/api/openrouter/key").json() == {
            "set": False,
            "hint": None,
            "check": None,
        }
        assert servers(client) == ["ollama.test"]
        assert not (tmp_path / "data" / "openrouter-key").exists()
        assert client.delete("/api/openrouter/key").status_code == 204  # nothing to remove
    with client_for(tmp_path, fake) as client:
        assert client.get("/api/openrouter/key").json()["set"] is False


def test_a_key_openrouter_does_not_accept_is_not_stored(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        response = client.put("/api/openrouter/key", json={"key": "sk-or-v1-not-the-right-one"})
        assert response.status_code == 422
        assert response.json()["detail"] == (
            "OpenRouter does not accept this key, so it was not stored. Check that it was "
            "copied whole."
        )
        assert not (tmp_path / "data" / "openrouter-key").exists()
        assert client.get("/api/openrouter/key").json()["set"] is False
        # A good key stored before stays when a wrong one is pasted over it.
        client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
        client.put("/api/openrouter/key", json={"key": "sk-or-v1-not-the-right-one"})
        assert client.get("/api/openrouter/key").json()["hint"] == "…hown"


def test_a_key_that_cannot_be_checked_is_stored_and_says_so(tmp_path):
    fake = FakeOpenRouter()
    fake.down = True
    with client_for(tmp_path, fake) as client:
        response = client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
        assert response.status_code == 200
        assert response.json() == {
            "set": True,
            "hint": "…hown",
            "check": {
                "checked": False,
                "valid": None,
                "error": "The key is stored, but it could not be checked: Cannot reach OpenRouter.",
            },
        }
        assert "openrouter" in servers(client)
        check = client.get("/api/openrouter/key?check=true").json()["check"]
        assert check == {"checked": False, "valid": None, "error": "Cannot reach OpenRouter."}


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"key": "   "}, "Paste an OpenRouter key."),
        ({"key": "a b"}, "An OpenRouter key has no spaces in it; paste the key alone."),
        ({"key": "k" * 600}, "That is too long to be an OpenRouter key."),
    ],
)
def test_a_pasted_value_that_is_no_key_is_refused_without_asking(tmp_path, body, detail):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        response = client.put("/api/openrouter/key", json=body)
        assert response.status_code == 422 and response.json()["detail"] == detail
        assert fake.requests == []
        for wrong in ({}, {"key": None}, {"key": 5}, {"key": "k" * 3000}):
            assert client.put("/api/openrouter/key", json=wrong).status_code == 422


def test_without_a_key_a_session_cannot_move_to_openrouter(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(
            f"/api/sessions/{sid}", json={"model": PLAIN, "llm_server": "openrouter"}
        )
        assert response.status_code == 422
        assert response.json()["detail"] == (
            f"“{PLAIN}” is an OpenRouter model, and no OpenRouter key is stored. Add one in "
            "Settings, or pick another model."
        )
        client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
        response = client.patch(
            f"/api/sessions/{sid}", json={"model": PLAIN, "llm_server": "openrouter"}
        )
        assert response.status_code == 200
        assert response.json()["llm_server"] == "openrouter"
        # The key goes; the session keeps its model, which now says what is missing.
        client.delete("/api/openrouter/key")
        session = client.get(f"/api/sessions/{sid}").json()
        assert (session["model"], session["llm_server"]) == (PLAIN, "openrouter")
        response = client.patch(f"/api/sessions/{sid}", json={"llm_server": "openrouter"})
        assert response.status_code == 422 and "no OpenRouter key" in response.json()["detail"]


def test_openrouter_alone_waits_for_a_key(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake, ollama_urls=()) as client:
        assert servers(client) == []
        response = client.post("/api/sessions")
        assert response.status_code == 503
        client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
        session = client.post("/api/sessions").json()
        assert (session["model"], session["llm_server"]) == (PLAIN, "openrouter")


# -- the key never shows --


def test_the_key_never_shows_in_answers_logs_or_the_database(tmp_path):
    """Everything the API answers, every log line (loguru and the standard logging,
    at DEBUG) and the database files, through storing, checking, using and removing
    the key, and an answer from OpenRouter that repeats it."""
    fake = FakeOpenRouter()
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
    answers: list[str] = []
    try:
        with client_for(tmp_path, fake) as client:

            def ask(method: str, path: str, **kwargs) -> None:
                answers.append(client.request(method, path, **kwargs).text)

            ask("PUT", "/api/openrouter/key", json={"key": OPENROUTER_KEY})
            ask("GET", "/api/openrouter/key")
            ask("GET", "/api/openrouter/key?check=true")
            ask("GET", "/api/health")
            ask("GET", "/api/models")
            ask("POST", "/api/sessions")
            ask("PATCH", "/api/sessions/1", json={"model": PLAIN, "llm_server": "openrouter"})
            ask("GET", "/api/sessions/1")
            ask("GET", "/api/sessions")
            # OpenRouter repeating the key in an error.
            fake.key_answer = or_error(500, f"Internal error for key {OPENROUTER_KEY}")
            ask("GET", "/api/openrouter/key?check=true")
            ask("PUT", "/api/openrouter/key", json={"key": "sk-or-v1-wrong-key-0000"})
            ask("DELETE", "/api/openrouter/key")
            ask("PUT", "/api/openrouter/key", json={"key": OPENROUTER_KEY})
    finally:
        logger.remove(sink)
        root.removeHandler(handler)
        root.setLevel(old_level)
    assert any("OpenRouter key was stored" in line for line in lines)
    assert any(r["key"] for r in fake.requests)  # it was sent where it belongs
    for text in answers + lines:
        assert OPENROUTER_KEY not in text
    for path in (tmp_path / "data").glob("voicedm.db*"):
        assert OPENROUTER_KEY.encode() not in path.read_bytes()


# -- the catalogue and the saved models --


def test_the_catalogue_needs_no_key_and_is_read_once_an_hour(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        body = client.get("/api/openrouter/catalogue").json()
        assert body["stale"] is False and body["error"] is None and body["fetched_at"]
        models = {m["id"]: m for m in body["models"]}
        assert BATCH not in models  # batch only: cannot chat
        assert models[PLAIN]["saved"] is True  # saved on the first start
        assert models[LEVELS]["saved"] is False
        assert set(models[LEVELS]) == {
            "id", "name", "provider", "context_length", "prompt_price", "completion_price",
            "free", "created", "reasoning", "reasoning_choices", "reasoning_default", "saved",
        }  # fmt: skip
        assert models[LEVELS]["reasoning_choices"] == ["default", "max", "high", "low", "off"]
        assert [r["key"] for r in fake.requests] == [False]  # no key sent
        client.get("/api/openrouter/catalogue")
        assert len(fake.requests) == 1  # kept
        client.get("/api/openrouter/catalogue?refresh=true")
        assert len(fake.requests) == 2


def test_a_catalogue_that_cannot_be_read(tmp_path):
    fake = FakeOpenRouter()
    fake.down = True
    with client_for(tmp_path, fake) as client:
        response = client.get("/api/openrouter/catalogue")
        assert response.status_code == 502
        assert response.json()["detail"] == "Cannot reach OpenRouter."
        fake.down = False
        assert client.get("/api/openrouter/catalogue?refresh=true").status_code == 200
        fake.down = True
        body = client.get("/api/openrouter/catalogue?refresh=true").json()
        assert body["stale"] is True and body["error"] == "Cannot reach OpenRouter."
        assert body["models"]  # the copy read before


def test_models_are_saved_and_removed_key_or_not(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        response = client.put(f"/api/openrouter/saved/{LEVELS}")
        assert response.status_code == 200
        assert response.json()["saved"] is True and response.json()["added"] is True
        assert client.put(f"/api/openrouter/saved/{LEVELS}").json()["added"] is False
        assert client.put(f"/api/openrouter/saved/{FREE}").status_code == 200
        saved = client.get("/api/openrouter/saved").json()
        assert [m["name"] for m in saved] == [PLAIN, LEVELS, FREE]
        assert saved[1]["title"] == CATALOGUE[LEVELS].name
        assert saved[1]["context_length"] == CATALOGUE[LEVELS].context_length
        response = client.put(f"/api/openrouter/saved/{BATCH}")
        assert response.status_code == 404
        assert response.json()["detail"] == (
            f"OpenRouter does not list the model “{BATCH}” as one that can chat."
        )
        # A model that writes audio too (music) is not one to talk with.
        response = client.put(f"/api/openrouter/saved/{MUSIC}")
        assert response.status_code == 404
        assert MUSIC not in [
            m["id"] for m in client.get("/api/openrouter/catalogue").json()["models"]
        ]
        assert client.delete(f"/api/openrouter/saved/{FREE}").status_code == 204
        response = client.delete(f"/api/openrouter/saved/{FREE}")
        assert (
            response.status_code == 404 and response.json()["detail"] == f"“{FREE}” is not saved."
        )
        # The saved models are the openrouter server's models once a key is stored.
        assert "openrouter" not in servers(client)
        client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
        entry = client.get("/api/models").json()[-1]
        assert (entry["server"], entry["kind"], entry["can"], entry["error"]) == (
            "openrouter",
            "openrouter",
            [],
            None,
        )
        first = entry["models"][0]
        assert (first["name"], first["loaded"], first["reasoned"], first["offered"]) == (
            PLAIN,
            False,
            False,
            True,
        )
        assert entry["models"][1]["reasoning_choices"][1] == "max"
        assert client.get("/api/models").json()[0]["kind"] == "ollama"


# -- the reasoning setting against the model --


def on_openrouter(client: TestClient, model: str) -> int:
    client.put("/api/openrouter/key", json={"key": OPENROUTER_KEY})
    client.put(f"/api/openrouter/saved/{model}")
    sid = client.post("/api/sessions").json()["id"]
    response = client.patch(
        f"/api/sessions/{sid}", json={"model": model, "llm_server": "openrouter"}
    )
    assert response.status_code == 200, response.text
    return sid


def test_a_level_is_taken_only_by_a_model_that_offers_it(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": "high"})
        assert response.status_code == 422
        assert response.json()["detail"] == (
            "The model “first-model:latest” does not take Reasoning “High”."
        )
        sid = on_openrouter(client, LEVELS)
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": "high"})
        assert response.status_code == 200
        assert response.json()["reasoning"] == "high" and response.json()["notice"] is None
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": "minimal"})
        assert response.status_code == 422
        assert "does not take Reasoning “Minimal”" in response.json()["detail"]


def test_off_is_refused_for_a_model_that_always_reasons(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        sid = on_openrouter(client, MANDATORY)
        response = client.patch(f"/api/sessions/{sid}", json={"reasoning": "off"})
        assert response.status_code == 422
        assert (
            response.json()["detail"] == f"The model “{MANDATORY}” does not take Reasoning “Off”."
        )


def test_a_new_model_without_the_session_s_level_goes_back_to_the_default(tmp_path):
    fake = FakeOpenRouter()
    with client_for(tmp_path, fake) as client:
        sid = on_openrouter(client, LEVELS)
        client.patch(f"/api/sessions/{sid}", json={"reasoning": "max"})
        response = client.patch(
            f"/api/sessions/{sid}",
            json={"model": "first-model:latest", "llm_server": "ollama.test"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["reasoning"] == "default"
        assert body["notice"] == {
            "key": "think",
            "message": "The model “first-model:latest” does not take Reasoning “Max”, so "
            "Reasoning is back to Model default.",
        }
        # A setting the new model has too stays.
        client.patch(f"/api/sessions/{sid}", json={"reasoning": "off"})
        response = client.patch(
            f"/api/sessions/{sid}", json={"model": LEVELS, "llm_server": "openrouter"}
        )
        assert response.json()["reasoning"] == "off" and response.json()["notice"] is None


def test_a_reasoning_changed_with_the_model_goes_to_the_call(tmp_path, offer):
    fake = FakeOpenRouter()
    bot = FakeBot()
    with client_for(tmp_path, fake, bot) as client:
        sid = on_openrouter(client, LEVELS)
        client.patch(f"/api/sessions/{sid}", json={"reasoning": "low"})
        client.post("/api/offer", json={**offer, "session_id": sid})
        client.patch(
            f"/api/sessions/{sid}",
            json={"model": "first-model:latest", "llm_server": "ollama.test"},
        )
    assert bot.settings_changes[-1] == {
        "model": "first-model:latest",
        "llm_server": "ollama.test",
        "reasoning": "default",
    }
