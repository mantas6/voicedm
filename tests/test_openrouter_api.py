"""OpenRouter through voicedm's own API, against the fake OpenRouter: the key pasted
into the page (stored, checked, removed), the ``openrouter`` server coming and going
with it, and the key never showing anywhere but in the requests to OpenRouter."""

import logging
from pathlib import Path

import httpx
import pytest
from fakes import (
    OPENROUTER_KEY,
    PLAIN,
    FakeBot,
    FakeOpenRouter,
    fake_upstreams,
    or_error,
)
from fastapi.testclient import TestClient
from loguru import logger

from voicedm.app import create_app
from voicedm.config import Config

URL = "http://openrouter.test/api/v1"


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
