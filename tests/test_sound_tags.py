"""Asking the model for Chatterbox's sound tags: the instruction added to the system
prompt, the cleaning of the tags it writes, and the per-session setting (stored,
copied, checked on change and changed mid-call).

What reaches the TTS during a call, and that the stored reply keeps the tags as
written, is covered with the rest of the call in ``test_pipeline.py``.
"""

import asyncio
import sqlite3
from collections.abc import Iterator

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner

from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot, settings_frames
from voicedm.config import Config
from voicedm.expressions import SOUNDS, with_sound_tags
from voicedm.memory import SUMMARY_HEADER, MemoryLLMService, summary_request
from voicedm.sound_tags import (
    DEFAULT_SOUND_TAG_PROMPT,
    TAGS,
    clean_tags,
    effective_sound_tag_prompt,
    spoken_system_prompt,
    stored_sound_tag_prompt,
)
from voicedm.storage import MIGRATIONS, Storage, migrate
from voicedm.tts_chatterbox import ChatterboxTTSService
from voicedm.upstream import Upstreams

TIMEOUT = 5.0
CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
DEFAULT = (
    "You can make a sound with your voice by writing one of these exact tags: [laugh], "
    "[chuckle], [sigh], [gasp], [cough], [clear throat], [sniff], [groan], [shush]. Use "
    "one only where a person would really make that sound; it adds to your words, so "
    'still say "oh" or "wow" where you would, and write no other stage directions or '
    "actions."
)


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


@pytest.fixture(scope="module")
def offer() -> dict:
    return make_offer()


def client_for(bot: FakeBot | None = None) -> TestClient:
    transport = httpx.MockTransport(fake_upstreams)
    return TestClient(create_app(CONFIG, transport=transport, bot=bot or FakeBot()))


# -- the instruction --


def test_the_built_in_instruction_lists_the_tags_the_conversion_knows():
    assert DEFAULT_SOUND_TAG_PROMPT == DEFAULT
    assert set(TAGS) == set(SOUNDS) | {"clear throat"}
    assert len(TAGS) == 9


def test_the_instruction_goes_after_the_prompt_only_when_asked_for():
    assert spoken_system_prompt("Be brief.") == "Be brief."
    assert spoken_system_prompt("Be brief.", False, "Make sounds.") == "Be brief."
    assert spoken_system_prompt("Be brief.", True) == f"Be brief.\n\n{DEFAULT}"
    assert spoken_system_prompt("Be brief.", True, "Make sounds.") == "Be brief.\n\nMake sounds."
    # Space at the end of the prompt, or around the instruction, makes no odd gaps.
    assert spoken_system_prompt("Be brief.\n\n", True, " Make sounds.\n") == (
        "Be brief.\n\nMake sounds."
    )
    # Without a prompt the instruction is the whole of it.
    assert spoken_system_prompt("", True) == DEFAULT
    assert spoken_system_prompt(" \n", True, "Make sounds.") == "Make sounds."
    assert spoken_system_prompt("") == ""


@pytest.mark.parametrize("text", [None, "", "  \n", DEFAULT, f"\n{DEFAULT}  "])
def test_no_own_text_is_stored_as_the_built_in_one(text):
    assert stored_sound_tag_prompt(text) is None
    assert effective_sound_tag_prompt(stored_sound_tag_prompt(text)) == DEFAULT


def test_own_text_is_stored_as_written():
    assert stored_sound_tag_prompt("Make sounds.\n") == "Make sounds.\n"
    assert effective_sound_tag_prompt("Make sounds.\n") == "Make sounds."
    assert effective_sound_tag_prompt(None) == DEFAULT


def test_the_summary_request_is_not_asked_for_sounds():
    """A fold has its own instruction; the session's system prompt, and so the one for
    sound tags, is not part of it."""
    messages = [{"role": "assistant", "content": "[laugh] Hello."}]
    (system, user) = summary_request("Summarise.", "", messages)
    assert system == {"role": "system", "content": "Summarise."}
    assert "[laugh]" in user["content"]  # what was said, as stored
    assert "exact tags" not in system["content"] + user["content"]


# -- the filter --


@pytest.mark.parametrize("tag", TAGS)
def test_a_known_tag_passes_unchanged(tag):
    for text in (f"[{tag}]", f"[{tag}] Hello.", f"Well [{tag}] hello.", f"Hello. [{tag}]"):
        assert clean_tags(text) == text


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("[Laugh] That's funny.", "[laugh] That's funny."),
        ("[LAUGH]", "[laugh]"),
        ("[laughs] That's funny.", "[laugh] That's funny."),
        ("[laughing]", "[laugh]"),
        ("[laughed]", "[laugh]"),
        ("[laughter]", "[laugh]"),
        ("[chuckles softly] Yes.", "[chuckle] Yes."),
        ("[sighs]", "[sigh]"),
        ("[Sighs deeply] Fine.", "[sigh] Fine."),
        ("[gasps]", "[gasp]"),
        ("[coughing]", "[cough]"),
        ("[clears throat] Right.", "[clear throat] Right."),
        ("[Clear Throat]", "[clear throat]"),
        ("[clear-throat]", "[clear throat]"),
        ("[clears her throat]", "[clear throat]"),
        ("[sniffs]", "[sniff]"),
        ("[sniffles]", "[sniff]"),
        ("[groans]", "[groan]"),
        ("[moans]", "[groan]"),
        ("[shushes]", "[shush]"),
        ("[shhh]", "[shush]"),
        ("[snickers]", "[chuckle]"),
        ("[ laugh ]", "[laugh]"),
        ("[sighs and laughs]", "[sigh] [laugh]"),
    ],
)
def test_a_near_miss_becomes_the_tag(text, cleaned):
    assert clean_tags(text) == cleaned


@pytest.mark.parametrize("action", ["giggles", "sighs softly", "clears his throat", "moans"])
def test_a_word_for_a_sound_becomes_what_the_action_becomes(action):
    """The same words as the conversion of actions between asterisks, from the same
    vocabulary."""
    assert clean_tags(f"[{action}] Fine.") == with_sound_tags(f"*{action}* Fine.")


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        # At the start, in the middle and at the end.
        ("[smiles] Hello there.", "Hello there."),
        ("Hello [smiles] there.", "Hello there."),
        ("Hello there. [smiles]", "Hello there."),
        ("Hello there [smiles]", "Hello there"),
        # Up to four words, any letter case.
        ("[Shrug] Whatever.", "Whatever."),
        ("[smiles warmly] Hi.", "Hi."),
        ("[leans in close slowly] Listen.", "Listen."),
        ("[pause] So.", "So."),
        # Punctuation around it.
        ("Sure, [shrugs].", "Sure."),
        ("Sure [shrugs].", "Sure."),
        ("Hello [smiles], friend.", "Hello, friend."),
        ("Well, [pause], I think so.", "Well, I think so."),
        ("Okay. [shrugs].", "Okay."),
        ("Really [shrugs]?", "Really?"),
        ("[shrugs], whatever.", "whatever."),
        ("Well — [pause] — fine.", "Well — fine."),
        ("Fine, [shrugs]", "Fine"),
        # Several, and next to each other.
        ("[smiles][nods] Okay.", "Okay."),
        ("[smiles] [nods] Okay [waves].", "Okay."),
        ("[smiles] Hi, [pause] you. [waves]", "Hi, you."),
        ("[laugh] [smiles] [sigh]", "[laugh] [sigh]"),
        ("[laughs][smiles] Hi.", "[laugh] Hi."),
        ("[smiles] [laughs] Hi.", "[laugh] Hi."),
        # Only the spaces next to the tag change.
        ("A  b [smiles] c  d.", "A  b c  d."),
    ],
)
def test_other_short_text_in_brackets_is_left_out_tidily(text, cleaned):
    assert clean_tags(text) == cleaned


@pytest.mark.parametrize(
    "text",
    [
        "See note [1].",
        "As in [see section 2].",
        "Read [the docs](https://example.org) first.",
        "A [very long aside that is not a tag at all].",
        "Pick [a/b] or [c-3].",
        "Write [x=1] there.",
        "An empty [] pair.",
        "No brackets at all, *smiles* and all.",
        "  Spaces  are   kept. ",
        "",
    ],
)
def test_content_in_brackets_is_left_alone(text):
    assert clean_tags(text) == text


def test_content_stays_beside_a_tag_that_goes():
    assert clean_tags("See [1], [smiles] and [laughs].") == "See [1], and [laugh]."


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("And then. [clear thro", "And then."),
        ("And then [clear throat", "And then"),
        ("Fine [", "Fine"),
        ("[sigh] Fine [lau", "[sigh] Fine"),
        # Text that is not a tag stays, closed or not.
        ("See [section 2", "See [section 2"),
    ],
)
def test_a_tag_cut_off_at_the_end_is_left_out(text, cleaned):
    assert clean_tags(text) == cleaned


@pytest.mark.parametrize("text", ["[shrug]", "[shrug].", "[smiles] [nods]", " [pause] ...", "["])
def test_nothing_is_left_to_say(text):
    assert clean_tags(text) == ""


def test_a_sentence_that_is_only_a_tag_is_kept():
    assert clean_tags("[laugh]") == "[laugh]"
    assert clean_tags("[laughs].") == "[laugh]."


def test_with_both_options_the_converted_actions_pass_untouched():
    for text in ("*laughs* Hi.", "*sighs and coughs* So.", "*clears her throat* Now."):
        converted = with_sound_tags(text)
        assert converted != text
        assert clean_tags(converted) == converted
    # Both kinds in one sentence; a sound written twice stays twice.
    text = "*gasps* [gasp] Oh [smiles] no."
    assert clean_tags(with_sound_tags(text)) == "[gasp] [gasp] Oh no."


@pytest.mark.parametrize(
    ("expressions", "sound_tags", "sent"),
    [
        (False, False, "*sighs* [Laughs] Hi [smiles]."),
        (True, False, "[sigh] [Laughs] Hi [smiles]."),
        (False, True, "*sighs* [laugh] Hi."),
        (True, True, "[sigh] [laugh] Hi."),
    ],
)
def test_the_tts_request_text_with_each_setting(expressions, sound_tags, sent):
    tts = ChatterboxTTSService(
        base_url="http://tts.test",
        voice="v",
        client=None,
        expressions=expressions,
        sound_tags=sound_tags,
    )
    assert tts.request_text("*sighs* [Laughs] Hi [smiles].") == sent


# -- storing it --


async def test_version_16_database_has_it_off_with_the_built_in_text(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:16])
    assert migrate(conn) == 16
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " expressions) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 1)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["sound_tags"], session["sound_tag_prompt"]) == (False, None)
    assert (session["expressions"], session["updated_at"]) == (True, "u")
    s.close()


async def test_a_session_stores_its_sound_tag_setting(store):
    session = await store.create_session("m", "v", "p")
    assert (session["sound_tags"], session["sound_tag_prompt"]) == (False, None)
    own = await store.create_session("m", "v", "p", sound_tags=True, sound_tag_prompt="Mine.")
    assert (own["sound_tags"], own["sound_tag_prompt"]) == (True, "Mine.")
    changed = await store.update_session(session["id"], sound_tags=True, sound_tag_prompt="X")
    assert (changed["sound_tags"], changed["sound_tag_prompt"]) == (True, "X")
    back = await store.update_session(session["id"], sound_tag_prompt=None)
    assert back["sound_tag_prompt"] is None
    assert {s["sound_tags"] for s in await store.list_sessions()} == {True}


# -- the setting --


def test_sessions_start_without_it_and_copy_both_values():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["sound_tags"] is False
        assert first["sound_tag_prompt"] is None
        assert first["sound_tag_prompt_effective"] == DEFAULT
        assert first["sound_tag_prompt_default"] == DEFAULT
        client.patch(
            f"/api/sessions/{first['id']}", json={"sound_tags": True, "sound_tag_prompt": "Mine."}
        )
        second = client.post("/api/sessions").json()
        assert (second["sound_tags"], second["sound_tag_prompt"]) == (True, "Mine.")
        assert second["sound_tag_prompt_effective"] == "Mine."
        # Separate from the conversion of actions.
        assert (first["expressions"], second["expressions"]) == (False, False)
        client.patch(f"/api/sessions/{first['id']}", json={"sound_tag_prompt": None})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert (copy["sound_tags"], copy["sound_tag_prompt"]) == (True, None)


def test_patch_switches_it_and_stores_the_text():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        on = client.patch(f"/api/sessions/{sid}", json={"sound_tags": True}).json()
        assert on["sound_tags"] is True
        assert on["expressions"] is False
        own = client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": "Make sounds."})
        assert own.status_code == 200
        assert own.json()["sound_tag_prompt"] == "Make sounds."
        assert own.json()["sound_tag_prompt_effective"] == "Make sounds."
        listed = client.get("/api/sessions").json()
        assert [(s["sound_tags"], s["sound_tag_prompt"]) for s in listed] == [
            (True, "Make sounds.")
        ]
        assert listed[0]["sound_tag_prompt_effective"] == "Make sounds."
        off = client.patch(f"/api/sessions/{sid}", json={"sound_tags": False}).json()
        assert (off["sound_tags"], off["sound_tag_prompt"]) == (False, "Make sounds.")


@pytest.mark.parametrize("text", [None, "", "   ", DEFAULT, f"{DEFAULT}\n"])
def test_the_built_in_text_or_none_is_stored_as_null(text):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": "Mine."})
        reset = client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": text}).json()
        assert reset["sound_tag_prompt"] is None
        assert reset["sound_tag_prompt_effective"] == DEFAULT


def test_the_text_may_be_2000_characters_long():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        longest = client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": "a" * 2000})
        assert longest.status_code == 200
        response = client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": "a" * 2001})
        assert response.status_code == 422
        assert client.get(f"/api/sessions/{sid}").json()["sound_tag_prompt"] == "a" * 2000


@pytest.mark.parametrize(
    "body",
    [
        {"sound_tags": None},
        {"sound_tags": "yes"},
        {"sound_tags": 1},
        {"sound_tag_prompt": 5},
        {"sound_tag_prompt": ["a"]},
        {"sound_tag_prompt_effective": "x"},
    ],
)
def test_patch_rejects_what_is_not_a_setting(body):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.patch(f"/api/sessions/{sid}", json=body).status_code == 422
        session = client.get(f"/api/sessions/{sid}").json()
        assert (session["sound_tags"], session["sound_tag_prompt"]) == (False, None)


def test_changes_mid_call_go_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"sound_tags": True})
        client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": DEFAULT})
        client.patch(f"/api/sessions/{sid}", json={"sound_tag_prompt": "Mine."})
    assert bot.settings_changes == [
        {"sound_tags": True},
        {"sound_tag_prompt": None},
        {"sound_tag_prompt": "Mine."},
    ]


def test_settings_frames_put_the_system_instruction_together():
    (frame,) = settings_frames({"system_prompt": "p"})
    assert frame.delta.system_instruction == "p"
    changes = {"system_prompt": "p", "sound_tags": True, "sound_tag_prompt": None}
    (frame,) = settings_frames(changes)
    assert frame.delta.system_instruction == f"p\n\n{DEFAULT}"
    (frame,) = settings_frames({**changes, "sound_tag_prompt": "Mine."})
    assert frame.delta.system_instruction == "p\n\nMine."
    (frame,) = settings_frames({**changes, "sound_tags": False, "sound_tag_prompt": "Mine."})
    assert frame.delta.system_instruction == "p"


# -- in the call the bot builds --


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


def walk(processor: FrameProcessor) -> Iterator[FrameProcessor]:
    yield processor
    for inner in processor.processors:
        yield from walk(inner)


async def test_the_call_asks_for_sounds_as_set_and_follows_changes(store):
    """The changes go the way a PATCH sends them (``ActiveCall.update_settings``)
    through the pipeline the bot builds: the system instruction is put together
    again from all three settings, the summary stays after it, and the TTS cleans
    tags only while the setting is on."""
    session = await store.create_session(
        "m", "v", "Be brief.", ollama_server="ollama.test", sound_tags=True
    )
    await store.set_summary(session["id"], "They like tea.", 0)
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    connection = SmallWebRTCConnection()
    connection.send_app_message = lambda message: None
    worker, memory = await bot._prepare(connection, upstreams, store, call, tasks)
    (llm,) = [p for p in walk(worker.pipeline) if isinstance(p, MemoryLLMService)]
    (tts,) = [p for p in walk(worker.pipeline) if isinstance(p, ChatterboxTTSService)]
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    async def instruction_becomes(expected: str) -> None:
        async with asyncio.timeout(TIMEOUT):
            while llm.settings.system_instruction != expected:  # noqa: ASYNC110
                await asyncio.sleep(0.01)

    summary = f"\n\n{SUMMARY_HEADER}\nThey like tea."
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert llm.settings.system_instruction == f"Be brief.\n\n{DEFAULT}{summary}"
        assert (tts.sound_tags, tts.expressions) == (True, False)
        await call.update_settings({"sound_tag_prompt": "Make sounds."})
        await instruction_becomes(f"Be brief.\n\nMake sounds.{summary}")
        await call.update_settings({"system_prompt": "Be kind."})
        await instruction_becomes(f"Be kind.\n\nMake sounds.{summary}")
        await call.update_settings({"sound_tags": False})
        await instruction_becomes(f"Be kind.{summary}")
        assert tts.sound_tags is False
        await call.update_settings({"sound_tags": True})
        await instruction_becomes(f"Be kind.\n\nMake sounds.{summary}")
        assert tts.sound_tags is True
        # The session's own prompt is never changed.
        assert (await store.get_session(session["id"]))["system_prompt"] == "Be brief."
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()
