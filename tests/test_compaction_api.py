"""The compaction settings of a session and "Compact now", in a call and without one."""

import asyncio
import json
from contextlib import asynccontextmanager

import httpx
from fakes import FakeBot, fake_upstreams, make_offer_async

from voicedm.app import create_app
from voicedm.config import DEFAULT_COMPACTION_PROMPT, Config

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))


@asynccontextmanager
async def running(handler=fake_upstreams, bot: FakeBot | None = None):
    """The app with its lifespan, an HTTP client into it, and its store."""
    app = create_app(CONFIG, transport=httpx.MockTransport(handler), bot=bot or FakeBot())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
            yield client, app.state.store


async def session_with(client: httpx.AsyncClient, store, exchanges: int = 2, **settings) -> int:
    sid = (await client.post("/api/sessions")).json()["id"]
    if settings:
        assert (await client.patch(f"/api/sessions/{sid}", json=settings)).status_code == 200
    for i in range(exchanges):
        await store.add_message(sid, "user", f"Question {i}?")
        await store.add_message(sid, "assistant", f"Answer {i}.", model="first-model:latest")
    return sid


def summary_server(seen: list[dict], reply=None):
    """Ollama's model list, and answers to summary requests: ``reply`` (a text or a
    response), after ``wait`` if it is an event."""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/chat":
            return fake_upstreams(request)
        seen.append(json.loads(request.content))
        answer = reply
        if isinstance(answer, asyncio.Event):
            await answer.wait()
            answer = "Late."
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json={"message": {"role": "assistant", "content": answer}})

    return handler


async def test_a_session_compacts_separately_and_keeps_about_half_until_changed():
    async with running() as (client, store):
        session = (await client.post("/api/sessions")).json()
        assert (session["compaction"], session["compaction_keep"]) == ("separate", -1)
        assert session["compaction_prompt"] is None
        assert session["compaction_prompt_effective"] == DEFAULT_COMPACTION_PROMPT
        assert session["compaction_prompt_default"] == DEFAULT_COMPACTION_PROMPT
        assert session["compacting"] is False
        sid = session["id"]
        changed = await client.patch(
            f"/api/sessions/{sid}",
            json={"compaction": "chat", "compaction_keep": 4, "compaction_prompt": "Sum up."},
        )
        assert changed.status_code == 200
        body = changed.json()
        assert (body["compaction"], body["compaction_keep"]) == ("chat", 4)
        assert body["compaction_prompt"] == body["compaction_prompt_effective"] == "Sum up."
        # A new session copies them.
        copy = (await client.post("/api/sessions")).json()
        assert (copy["compaction"], copy["compaction_keep"], copy["compaction_prompt"]) == (
            "chat",
            4,
            "Sum up.",
        )
        # The built-in text, an empty one or null go back to the built-in one.
        for back in (f" {DEFAULT_COMPACTION_PROMPT} ", "", None):
            body = (
                await client.patch(f"/api/sessions/{sid}", json={"compaction_prompt": back})
            ).json()
            assert body["compaction_prompt"] is None


async def test_compaction_settings_are_checked():
    async with running() as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        for wrong in (
            {"compaction": "fast"},
            {"compaction": None},
            {"compaction_keep": 3},
            {"compaction_keep": "4"},
            {"compaction_keep": None},
            {"compaction_prompt": "x" * 2001},
        ):
            response = await client.patch(f"/api/sessions/{sid}", json=wrong)
            assert response.status_code == 422, wrong


async def test_compaction_settings_changed_mid_call_go_to_the_call():
    bot = FakeBot()
    async with running(bot=bot) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        offer = await make_offer_async()
        assert (
            await client.post("/api/offer", json={**offer, "session_id": sid})
        ).status_code == 200
        await asyncio.sleep(0.05)
        body = {"compaction": "chat", "compaction_keep": 0, "compaction_prompt": "Sum up."}
        await client.patch(f"/api/sessions/{sid}", json=body)
    assert bot.settings_changes == [body]


async def test_compact_now_in_a_call_starts_the_call_s_fold():
    bot = FakeBot()
    async with running(bot=bot) as (client, store):
        sid = (await client.post("/api/sessions")).json()["id"]
        offer = await make_offer_async()
        assert (
            await client.post("/api/offer", json={**offer, "session_id": sid})
        ).status_code == 200
        await asyncio.sleep(0.05)
        started = await client.post(f"/api/sessions/{sid}/compact")
        assert (started.status_code, started.json()) == (202, {"state": "started"})
        bot.compacts.append("A compaction is running already.")
        refused = await client.post(f"/api/sessions/{sid}/compact")
        assert (refused.status_code, refused.json()["detail"]) == (
            409,
            "A compaction is running already.",
        )
    assert bot.compacted == 2


async def test_compact_now_without_a_call_writes_the_summary_in_the_chat():
    seen: list[dict] = []
    async with running(summary_server(seen, "They asked twice.")) as (client, store):
        sid = await session_with(client, store, 3, compaction="chat", compaction_keep=2)
        response = await client.post(f"/api/sessions/{sid}/compact")
        assert response.status_code == 200, response.text
        messages = (await client.get(f"/api/sessions/{sid}")).json()["messages"]
        assert response.json() == {
            "state": "done",
            "summary": "They asked twice.",
            "summary_upto": messages[3]["id"],
            "folded": 4,
            "kept": 2,
        }
        session = (await client.get(f"/api/sessions/{sid}")).json()
        assert (session["summary"], session["summary_upto"]) == (
            "They asked twice.",
            messages[3]["id"],
        )
    (request,) = seen
    assert request["model"] == "first-model:latest"
    assert [m["content"] for m in request["messages"][1:-1]] == [
        "Question 0?",
        "Answer 0.",
        "Question 1?",
        "Answer 1.",
    ]
    assert request["messages"][-1] == {"role": "user", "content": DEFAULT_COMPACTION_PROMPT}


async def test_compact_now_without_a_call_says_why_it_did_not():
    seen: list[dict] = []
    down = httpx.Response(500, json={"error": "out of memory"})
    async with running(summary_server(seen, down)) as (client, store):
        sid = await session_with(client, store, 1)
        little = await client.post(f"/api/sessions/{sid}/compact")
        assert (little.status_code, little.json()["detail"]) == (
            409,
            "There is too little to compact: only 2 messages after the summary.",
        )
        await store.add_message(sid, "user", "More?")
        failed = await client.post(f"/api/sessions/{sid}/compact")
        assert failed.status_code == 502
        assert failed.json()["detail"] == (
            "The language model server (Ollama) returned an error (HTTP 500): out of memory. "
            "The context size may be too large for the server's memory: choose a smaller one "
            "in Settings, under Model (Context size)."
        )
        assert (await client.get(f"/api/sessions/{sid}")).json()["summary"] == ""
        assert (await client.post("/api/sessions/999/compact")).status_code == 404
    assert len(seen) == 1


async def test_a_call_stops_a_compaction_without_a_call():
    seen: list[dict] = []
    never = asyncio.Event()
    bot = FakeBot()
    async with running(summary_server(seen, never), bot) as (client, store):
        sid = await session_with(client, store, 2)
        compacting = asyncio.create_task(client.post(f"/api/sessions/{sid}/compact"))
        while not seen:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        assert (await client.get(f"/api/sessions/{sid}")).json()["compacting"] is True
        again = await client.post(f"/api/sessions/{sid}/compact")
        assert (again.status_code, again.json()["detail"]) == (
            409,
            "A compaction is running already.",
        )
        offer = await make_offer_async()
        assert (
            await client.post("/api/offer", json={**offer, "session_id": sid})
        ).status_code == 200
        stopped = await compacting
        assert (stopped.status_code, stopped.json()["detail"]) == (
            409,
            "The compaction stopped: a call started on this session.",
        )
        session = (await client.get(f"/api/sessions/{sid}")).json()
        assert (session["summary"], session["compacting"]) == ("", False)
    assert len(bot.calls) == 1
