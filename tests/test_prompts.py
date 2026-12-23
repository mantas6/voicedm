import httpx
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient

from voicedm.app import create_app
from voicedm.config import Config

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


def client_for() -> TestClient:
    return TestClient(
        create_app(CONFIG, transport=httpx.MockTransport(fake_upstreams), bot=FakeBot())
    )


def test_prompts_are_created_and_listed_by_name():
    with client_for() as client:
        assert client.get("/api/prompts").json() == []
        response = client.post("/api/prompts", json={"name": "  pirate ", "text": "Arr."})
        assert response.status_code == 201
        pirate = response.json()
        assert (pirate["name"], pirate["text"]) == ("pirate", "Arr.")  # name trimmed
        assert set(pirate) == {"id", "name", "text", "created_at", "updated_at"}
        client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."})
        client.post("/api/prompts", json={"name": "Nothing", "text": ""})
        listed = client.get("/api/prompts").json()
    assert [(p["name"], p["text"]) for p in listed] == [
        ("Brief", "Be brief."),
        ("Nothing", ""),
        ("pirate", "Arr."),
    ]


def test_a_taken_name_is_refused_with_409():
    with client_for() as client:
        client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."})
        other = client.post("/api/prompts", json={"name": "Long", "text": "x"}).json()
        response = client.post("/api/prompts", json={"name": "brief", "text": "y"})
        assert response.status_code == 409
        assert response.json()["detail"] == "A saved prompt is already called “brief”."
        response = client.patch(f"/api/prompts/{other['id']}", json={"name": "BRIEF"})
        assert response.status_code == 409
        assert "already called" in response.json()["detail"]
        assert [p["name"] for p in client.get("/api/prompts").json()] == ["Brief", "Long"]


def test_bad_prompt_bodies_are_rejected():
    with client_for() as client:
        prompt = client.post("/api/prompts", json={"name": "A", "text": "a"}).json()
        url = f"/api/prompts/{prompt['id']}"
        for body in (
            {"name": "", "text": "x"},
            {"name": "   ", "text": "x"},
            {"name": "x" * 101, "text": "x"},
            {"name": "B"},
            {"text": "x"},
            {"name": "B", "text": "x" * 20001},
            {"name": "B", "text": "x", "extra": 1},
            {"name": None, "text": "x"},
        ):
            assert client.post("/api/prompts", json=body).status_code == 422, body
        for body in (
            {"name": ""},
            {"name": None},
            {"text": None},
            {"text": "x" * 20001},
            {"id": 2},
        ):
            assert client.patch(url, json=body).status_code == 422, body
        assert (
            client.post("/api/prompts", json={"name": "B", "text": "x" * 20000}).status_code == 201
        )


def test_prompts_are_changed_and_deleted():
    with client_for() as client:
        prompt = client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."}).json()
        url = f"/api/prompts/{prompt['id']}"
        renamed = client.patch(url, json={"name": "Short"}).json()
        assert (renamed["name"], renamed["text"]) == ("Short", "Be brief.")
        changed = client.patch(url, json={"text": "Be very brief."}).json()
        assert (changed["name"], changed["text"]) == ("Short", "Be very brief.")
        both = client.patch(url, json={"name": "Tiny", "text": "One word."}).json()
        assert (both["name"], both["text"]) == ("Tiny", "One word.")
        same = client.patch(url, json={"name": "tiny"}).json()  # its own name in other case
        assert same["name"] == "tiny"
        assert client.delete(url).status_code == 204
        assert client.get("/api/prompts").json() == []
        assert client.delete(url).status_code == 404
        assert client.patch(url, json={"name": "x"}).status_code == 404
        assert client.patch("/api/prompts/999", json={"name": "x"}).status_code == 404


def test_sessions_keep_their_own_copy_of_a_prompt():
    with client_for() as client:
        prompt = client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."}).json()
        session = client.post("/api/sessions").json()
        url = f"/api/sessions/{session['id']}"
        # The page picks a saved prompt by copying its text into the session.
        assert client.patch(url, json={"system_prompt": prompt["text"]}).status_code == 200
        client.patch(f"/api/prompts/{prompt['id']}", json={"text": "Be long-winded."})
        assert client.get(url).json()["system_prompt"] == "Be brief."
        client.delete(f"/api/prompts/{prompt['id']}")
        assert client.get(url).json()["system_prompt"] == "Be brief."


def test_a_session_remembers_the_saved_prompt_its_text_came_from():
    with client_for() as client:
        prompt = client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."}).json()
        session = client.post("/api/sessions").json()
        assert session["prompt_id"] is None
        url = f"/api/sessions/{session['id']}"
        picked = client.patch(url, json={"system_prompt": "Be brief.", "prompt_id": prompt["id"]})
        assert picked.json()["prompt_id"] == prompt["id"]
        # Editing the text keeps it, so the page can still offer to save over it.
        edited = client.patch(url, json={"system_prompt": "Be brief and kind."}).json()
        assert edited["prompt_id"] == prompt["id"]
        client.patch(f"/api/prompts/{prompt['id']}", json={"name": "Short"})
        assert client.get(url).json()["prompt_id"] == prompt["id"]  # renamed: same prompt
        # A new session copies it with the text.
        assert client.post("/api/sessions").json()["prompt_id"] == prompt["id"]
        assert client.patch(url, json={"prompt_id": None}).json()["prompt_id"] is None


def test_a_deleted_saved_prompt_is_forgotten_by_its_sessions():
    with client_for() as client:
        prompt = client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."}).json()
        session = client.post("/api/sessions").json()
        url = f"/api/sessions/{session['id']}"
        client.patch(url, json={"system_prompt": "Be brief.", "prompt_id": prompt["id"]})
        updated_at = client.get(url).json()["updated_at"]
        client.delete(f"/api/prompts/{prompt['id']}")
        after = client.get(url).json()
        assert (after["prompt_id"], after["system_prompt"]) == (None, "Be brief.")
        assert after["updated_at"] == updated_at  # not counted as a use
        # A page that has not heard of the delete yet still gets its text stored.
        response = client.patch(url, json={"system_prompt": "Be kind.", "prompt_id": prompt["id"]})
        assert response.status_code == 200
        assert (response.json()["system_prompt"], response.json()["prompt_id"]) == (
            "Be kind.",
            None,
        )


def test_bad_prompt_ids_are_rejected():
    with client_for() as client:
        url = f"/api/sessions/{client.post('/api/sessions').json()['id']}"
        for value in ("1", 1.5, True, [1]):
            assert client.patch(url, json={"prompt_id": value}).status_code == 422, value


def test_the_saved_prompt_of_a_session_is_not_sent_to_its_call():
    bot = FakeBot()
    with TestClient(
        create_app(CONFIG, transport=httpx.MockTransport(fake_upstreams), bot=bot)
    ) as client:
        prompt = client.post("/api/prompts", json={"name": "Brief", "text": "Be brief."}).json()
        sid = client.post("/api/sessions").json()["id"]
        offer = {**make_offer(), "session_id": sid}
        assert client.post("/api/offer", json=offer).status_code == 200
        url = f"/api/sessions/{sid}"
        client.patch(url, json={"system_prompt": "Be brief.", "prompt_id": prompt["id"]})
        client.patch(url, json={"prompt_id": None})
    assert bot.settings_changes == [{"system_prompt": "Be brief."}]
