"""The silence timer: the settings (how long, and the text the model gets: stored,
copied, checked, sent to a running call), how the silence is stored, titled and
folded, when the timer runs, and a silence answered in a real pipeline."""

import asyncio
import re
import sqlite3
from pathlib import Path

import httpx
import pytest
from fakes import FakeBot, fake_upstreams, make_offer
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner
from test_pipeline import Call, ended_with, eventually, next_call

from voicedm import app as app_module
from voicedm import bot as bot_module
from voicedm import storage
from voicedm.app import ActiveCall, create_app
from voicedm.bot import Bot, settings_frames
from voicedm.config import SILENCE_TIMEOUTS, Config
from voicedm.memory import build_context, live_prefix, recent_messages, transcript
from voicedm.silence import (
    DEFAULT_SILENCE_MESSAGE,
    MAX_SILENCES_IN_A_ROW,
    SilenceTimer,
    effective_silence_message,
    stored_silence_message,
)
from voicedm.storage import MIGRATIONS, SILENCE, Storage, migrate
from voicedm.upstream import Upstreams

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
OFFERED = list(SILENCE_TIMEOUTS)
DEFAULT = "[The user has said nothing for a while.]"
OWN = "Go on with the story."
TIMEOUT = 5.0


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


# -- storing it --


async def test_older_sessions_have_the_timer_off_and_plain_messages(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:13])
    assert migrate(conn) == 13
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', 'Be brief.')"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'Hi', 'c')"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["silence_timeout"], session["title"], session["updated_at"]) == (0, "Hi", "u")
    assert [m["kind"] for m in await s.messages(1)] == [None]
    s.close()


async def test_a_session_stores_its_timer(store):
    session = await store.create_session("m", "v", "p")
    assert session["silence_timeout"] == 0
    other = await store.create_session("m", "v", "p", silence_timeout=60)
    assert other["silence_timeout"] == 60
    changed = await store.update_session(session["id"], silence_timeout=30)
    assert changed["silence_timeout"] == 30
    assert {s["silence_timeout"] for s in await store.list_sessions()} == {30, 60}


async def test_version_17_database_has_the_built_in_message(tmp_path, monkeypatch):
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:17])
    assert migrate(conn) == 17
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt,"
        " silence_timeout) VALUES ('c', 'u', 'm', 'v', 'Be brief.', 30)"
    )
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    session = await s.get_session(1)
    assert (session["silence_timeout"], session["silence_message"]) == (30, None)
    assert session["updated_at"] == "u"
    s.close()


async def test_a_session_stores_its_message(store):
    session = await store.create_session("m", "v", "p")
    assert session["silence_message"] is None
    own = await store.create_session("m", "v", "p", silence_message=OWN)
    assert own["silence_message"] == OWN
    changed = await store.update_session(session["id"], silence_message="Say hello.")
    assert changed["silence_message"] == "Say hello."
    back = await store.update_session(session["id"], silence_message=None)
    assert back["silence_message"] is None


async def test_a_silence_is_stored_but_is_never_the_title_or_counted(store):
    sid = (await store.create_session("m", "v", "p"))["id"]
    await store.add_message(sid, "user", "Where are we going?")
    await store.add_message(sid, "assistant", "North.", model="m")
    silence = await store.add_message(sid, "user", DEFAULT_SILENCE_MESSAGE, kind=SILENCE)
    assert (silence["role"], silence["content"], silence["kind"]) == (
        "user",
        DEFAULT_SILENCE_MESSAGE,
        "silence",
    )
    session = await store.get_session(sid)
    assert session["title"] == "North."
    (listed,) = await store.list_sessions()
    assert (listed["title"], listed["message_count"]) == ("North.", 2)
    await store.add_message(sid, "assistant", "Still with me?", model="m")
    assert (await store.get_session(sid))["title"] == "Still with me?"
    assert [m["kind"] for m in await store.messages(sid)] == [None, None, "silence", None]
    with pytest.raises(ValueError):
        await store.add_message(sid, "user", "?", kind="cough")


async def test_a_session_with_only_silences_since_it_was_named_keeps_no_title(store):
    sid = (await store.create_session("m", "v", "p"))["id"]
    await store.add_message(sid, "user", DEFAULT_SILENCE_MESSAGE, kind=SILENCE)
    assert (await store.get_session(sid))["title"] is None


async def test_a_silence_with_its_own_text_is_still_a_silence(store):
    """Only the kind makes a silence: whatever its text, it is neither the title nor
    counted, and a message from the user with the same words is both."""
    sid = (await store.create_session("m", "v", "p"))["id"]
    await store.add_message(sid, "assistant", "Once upon a time.", model="m")
    await store.add_message(sid, "user", OWN, kind=SILENCE)
    (listed,) = await store.list_sessions()
    assert (listed["title"], listed["message_count"]) == ("Once upon a time.", 1)
    await store.add_message(sid, "user", OWN)
    (listed,) = await store.list_sessions()
    assert (listed["title"], listed["message_count"]) == (OWN, 2)
    assert [m["kind"] for m in await store.messages(sid)] == [None, SILENCE, None]


# -- the setting --


def test_sessions_start_with_the_timer_off_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["silence_timeout"] == 0
        client.patch(f"/api/sessions/{first['id']}", json={"silence_timeout": 60})
        assert client.post("/api/sessions").json()["silence_timeout"] == 60
        client.patch(f"/api/sessions/{first['id']}", json={"silence_timeout": 15})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert copy["silence_timeout"] == 15


@pytest.mark.parametrize("seconds", OFFERED)
def test_patch_takes_each_offered_timer(seconds):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"silence_timeout": seconds})
        assert response.status_code == 200
        assert client.get(f"/api/sessions/{sid}").json()["silence_timeout"] == seconds


@pytest.mark.parametrize("seconds", [None, 1, 5, 10, 45, 600, -1, 15.0, 0.5, "30", True, False])
def test_patch_rejects_any_other_timer(seconds):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        response = client.patch(f"/api/sessions/{sid}", json={"silence_timeout": seconds})
        assert response.status_code == 422, seconds
        assert client.get(f"/api/sessions/{sid}").json()["silence_timeout"] == 0


def test_a_timer_changed_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"silence_timeout": 30})
    assert bot.settings_changes == [{"silence_timeout": 30}]


# -- the message --


def test_the_built_in_message():
    assert DEFAULT_SILENCE_MESSAGE == DEFAULT


@pytest.mark.parametrize(
    "text",
    [None, "", "  \n", DEFAULT, f"\n{DEFAULT}  ", "[The user has said\n nothing for a while.]"],
)
def test_no_own_message_is_stored_as_the_built_in_one(text):
    assert stored_silence_message(text) is None
    assert effective_silence_message(stored_silence_message(text)) == DEFAULT


def test_an_own_message_is_stored_as_written_and_sent_on_one_line():
    assert stored_silence_message("Go on\nwith the story. ") == "Go on\nwith the story. "
    assert effective_silence_message("Go on\nwith the story. ") == OWN
    assert effective_silence_message(OWN) == OWN
    assert effective_silence_message(None) == DEFAULT


def test_sessions_start_with_the_built_in_message_and_copy_theirs():
    with client_for() as client:
        first = client.post("/api/sessions").json()
        assert first["silence_message"] is None
        assert first["silence_message_effective"] == DEFAULT
        assert first["silence_message_default"] == DEFAULT
        client.patch(f"/api/sessions/{first['id']}", json={"silence_message": OWN})
        second = client.post("/api/sessions").json()
        assert (second["silence_message"], second["silence_message_effective"]) == (OWN, OWN)
        client.patch(f"/api/sessions/{first['id']}", json={"silence_message": None})
        copy = client.post("/api/sessions", json={"copy_from": first["id"]}).json()
        assert (copy["silence_message"], copy["silence_message_effective"]) == (None, DEFAULT)
        copy = client.post("/api/sessions", json={"copy_from": second["id"]}).json()
        assert copy["silence_message"] == OWN


def test_patch_stores_an_own_message_apart_from_the_timer():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        own = client.patch(f"/api/sessions/{sid}", json={"silence_message": "Go on\nwith it."})
        assert own.status_code == 200
        assert own.json()["silence_message"] == "Go on\nwith it."
        assert own.json()["silence_message_effective"] == "Go on with it."
        assert own.json()["silence_timeout"] == 0
        listed = client.get("/api/sessions").json()
        assert [s["silence_message_effective"] for s in listed] == ["Go on with it."]
        timed = client.patch(f"/api/sessions/{sid}", json={"silence_timeout": 30}).json()
        assert (timed["silence_timeout"], timed["silence_message"]) == (30, "Go on\nwith it.")


@pytest.mark.parametrize("text", [None, "", "   ", DEFAULT, f"{DEFAULT}\n"])
def test_the_built_in_message_or_none_is_stored_as_null(text):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        client.patch(f"/api/sessions/{sid}", json={"silence_message": OWN})
        reset = client.patch(f"/api/sessions/{sid}", json={"silence_message": text}).json()
        assert reset["silence_message"] is None
        assert reset["silence_message_effective"] == DEFAULT


def test_the_message_may_be_2000_characters_long():
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        longest = client.patch(f"/api/sessions/{sid}", json={"silence_message": "a" * 2000})
        assert longest.status_code == 200
        response = client.patch(f"/api/sessions/{sid}", json={"silence_message": "a" * 2001})
        assert response.status_code == 422
        assert client.get(f"/api/sessions/{sid}").json()["silence_message"] == "a" * 2000


@pytest.mark.parametrize(
    "body",
    [
        {"silence_message": 5},
        {"silence_message": ["a"]},
        {"silence_message": True},
        {"silence_message_effective": "x"},
        {"silence_message_default": "x"},
    ],
)
def test_patch_rejects_what_is_not_a_message(body):
    with client_for() as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.patch(f"/api/sessions/{sid}", json=body).status_code == 422
        assert client.get(f"/api/sessions/{sid}").json()["silence_message"] is None


def test_a_message_changed_mid_call_goes_to_the_call(offer):
    bot = FakeBot()
    with client_for(bot) as client:
        sid = client.post("/api/sessions").json()["id"]
        assert client.post("/api/offer", json={**offer, "session_id": sid}).status_code == 200
        client.patch(f"/api/sessions/{sid}", json={"silence_message": OWN})
        client.patch(f"/api/sessions/{sid}", json={"silence_message": DEFAULT})
    assert bot.settings_changes == [{"silence_message": OWN}, {"silence_message": None}]
    # Nothing for the pipeline's services: the timer takes it.
    assert settings_frames({"silence_message": OWN}) == []


# -- memory --


def test_a_silence_is_in_the_context_and_the_fold_as_the_model_saw_it():
    stored = [
        {"id": 1, "role": "user", "content": "Hello.", "kind": None},
        {"id": 2, "role": "assistant", "content": "Hi there.", "kind": None},
        {"id": 3, "role": "user", "content": DEFAULT_SILENCE_MESSAGE, "kind": SILENCE},
        {"id": 4, "role": "assistant", "content": "Still there?", "kind": None},
    ]
    session = {"summary_upto": None}
    context = build_context(session, stored)
    assert context[2] == {"role": "user", "content": DEFAULT_SILENCE_MESSAGE}
    assert recent_messages(session, stored) == stored
    # A live context built the way the call adds a silence matches the stored one.
    assert live_prefix(context, stored[:3]) == 3
    assert f"User: {DEFAULT_SILENCE_MESSAGE}\nAssistant: Still there?" in transcript(stored)


# -- when the timer runs --


class Timer:
    """A silence timer fed the frames of a pipeline by hand."""

    def __init__(self, seconds: float = 0.05, limit: int = MAX_SILENCES_IN_A_ROW) -> None:
        self.user, self.output, self.other = FrameProcessor(), FrameProcessor(), FrameProcessor()
        self.fired = 0
        self.sent: list[str] = []  # the message of each silence
        self.timer = SilenceTimer(
            seconds, self._fire, user=self.user, output=self.output, limit=limit
        )

    async def _fire(self, message: str) -> None:
        self.fired += 1
        self.sent.append(message)

    async def push(self, frame, source=None) -> None:
        source = source or self.other
        await self.timer.on_push_frame(
            FramePushed(source, self.other, frame, FrameDirection.DOWNSTREAM, 0)
        )

    async def turn(self) -> None:
        """The user speaks and the bot answers, to the end."""
        await self.push(UserStartedSpeakingFrame())
        await self.push(UserStoppedSpeakingFrame())
        await self.reply()

    async def reply(self) -> None:
        await self.push(LLMContextFrame(context=LLMContext()), self.user)
        await self.push(BotStartedSpeakingFrame())
        await self.push(LLMFullResponseEndFrame(), self.output)
        await self.push(BotStoppedSpeakingFrame())

    async def quiet(self, seconds: float = 0.15) -> None:
        await asyncio.sleep(seconds)


async def test_the_timer_starts_once_the_reply_has_been_spoken():
    t = Timer()
    await t.push(UserStartedSpeakingFrame())
    await t.push(UserStoppedSpeakingFrame())
    await t.push(LLMContextFrame(context=LLMContext()), t.user)
    await t.quiet()  # thinking
    await t.push(BotStartedSpeakingFrame())
    await t.quiet()  # speaking
    await t.push(LLMFullResponseEndFrame(), t.output)
    assert not t.timer.running  # the last sentence is still playing
    await t.push(BotStoppedSpeakingFrame())
    assert t.timer.running
    await t.quiet()
    assert t.fired == 1


async def test_nothing_before_the_first_reply_of_the_call():
    t = Timer()
    await t.push(UserStartedSpeakingFrame())
    await t.push(UserStoppedSpeakingFrame())
    await t.push(BotStoppedSpeakingFrame())
    await t.quiet()
    assert (t.fired, t.timer.running) == (0, False)


async def test_a_pause_between_sentences_is_not_silence():
    t = Timer()
    await t.turn()
    await t.push(LLMContextFrame(context=LLMContext()), t.user)
    await t.push(BotStartedSpeakingFrame())
    await t.push(BotStoppedSpeakingFrame())  # the next sentence is late
    await t.quiet()
    assert (t.fired, t.timer.running) == (0, False)


async def test_speaking_stops_the_timer_and_a_turn_without_words_starts_it_again():
    t = Timer(seconds=0.1)
    await t.turn()
    await t.quiet(0.05)
    await t.push(UserStartedSpeakingFrame())
    assert not t.timer.running
    await t.quiet()
    assert t.fired == 0
    await t.push(UserStoppedSpeakingFrame())  # nothing was understood: no reply
    assert t.timer.running
    await t.quiet()
    assert t.fired == 1


async def test_speaking_over_a_reply_and_the_new_reply():
    t = Timer()
    await t.turn()
    await t.push(LLMContextFrame(context=LLMContext()), t.user)
    await t.push(BotStartedSpeakingFrame())
    await t.push(UserStartedSpeakingFrame())  # the reply's end never comes
    await t.push(BotStoppedSpeakingFrame())
    await t.push(UserStoppedSpeakingFrame())
    await t.push(LLMContextFrame(context=LLMContext()), t.user)
    await t.quiet()
    assert t.fired == 0
    await t.push(BotStartedSpeakingFrame())
    await t.push(LLMFullResponseEndFrame(), t.output)
    await t.push(BotStoppedSpeakingFrame())
    await t.quiet()
    assert t.fired == 1


async def test_no_silence_is_counted_while_a_summary_is_written():
    t = Timer()
    await t.turn()
    t.timer.hold(True)
    assert not t.timer.running
    await t.quiet()
    assert t.fired == 0
    t.timer.hold(False)
    assert t.timer.running
    await t.quiet()
    assert t.fired == 1


async def test_three_silences_in_a_row_then_it_waits_for_the_user():
    t = Timer()
    await t.turn()
    for count in range(1, MAX_SILENCES_IN_A_ROW + 1):
        await t.quiet()
        assert t.fired == count
        await t.reply()  # the bot answers the silence
    await t.quiet()
    assert (t.fired, t.timer.running) == (MAX_SILENCES_IN_A_ROW, False)
    # Speech without words is not the user saying something.
    await t.push(UserStartedSpeakingFrame())
    await t.push(UserStoppedSpeakingFrame())
    await t.quiet()
    assert t.fired == MAX_SILENCES_IN_A_ROW
    # Words are.
    t.timer.user_spoke()
    await t.reply()
    await t.quiet()
    assert t.fired == MAX_SILENCES_IN_A_ROW + 1


async def test_what_the_user_says_between_silences_starts_the_count_again():
    t = Timer(limit=2)
    await t.turn()
    await t.quiet()
    await t.reply()
    t.timer.user_spoke()  # the user said something, and the bot answered
    await t.reply()
    await t.quiet()
    await t.reply()
    await t.quiet()
    assert t.fired == 3


async def test_no_silence_is_counted_while_a_photo_is_described():
    t = Timer()
    await t.turn()
    t.timer.describing(True)
    t.timer.describing(True)  # two at once
    assert not t.timer.running
    t.timer.describing(False)
    await t.quiet()
    assert t.fired == 0
    t.timer.describing(False)
    t.timer.describing(False)  # one too many changes nothing
    assert t.timer.running
    await t.quiet()
    assert t.fired == 1


async def test_a_message_sent_meanwhile_stops_the_timer_until_its_reply():
    t = Timer()
    await t.turn()
    t.timer.user_spoke()
    t.timer.reply_requested()
    await t.quiet()
    assert t.fired == 0
    await t.push(LLMContextFrame(context=LLMContext()), t.user)
    await t.push(LLMFullResponseEndFrame(), t.output)
    await t.quiet()
    assert t.fired == 1


async def test_a_new_duration_applies_at_once():
    t = Timer(seconds=0)
    await t.turn()
    assert not t.timer.running  # off
    t.timer.set_seconds(10)
    assert t.timer.running  # on while the bot waits: counts from now
    t.timer.set_seconds(0.05)
    await t.quiet()
    assert t.fired == 1
    await t.reply()
    t.timer.set_seconds(0)
    assert not t.timer.running
    await t.quiet()
    assert t.fired == 1


async def test_it_sends_its_message_and_a_new_one_the_next_time():
    t = Timer()
    t.timer.message = OWN
    await t.turn()
    t.timer.message = "Say something."  # while it counts: this one goes
    await t.quiet()
    await t.reply()
    await t.quiet()
    assert t.sent == ["Say something.", "Say something."]
    t.timer.message = DEFAULT
    await t.reply()
    await t.quiet()
    assert t.sent == ["Say something.", "Say something.", DEFAULT]


async def test_the_call_ending_stops_it():
    t = Timer()
    await t.turn()
    await t.push(EndFrame())
    await t.quiet()
    assert (t.fired, t.timer.running) == (0, False)


# -- in a call --


class SilentCall(Call):
    """The test pipeline with the silence timer wired as the bot wires it."""

    def __init__(
        self,
        *args,
        silence: float,
        limit: int = MAX_SILENCES_IN_A_ROW,
        message: str = DEFAULT_SILENCE_MESSAGE,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.silence = SilenceTimer(
            silence,
            self._silent,
            message=message,
            user=self.aggregators.user(),
            output=self.output,
            limit=limit,
        )
        self.worker.add_observer(self.silence)

        @self.aggregators.user().event_handler("on_user_turn_message_added")
        async def on_user_message(aggregator, message) -> None:
            self.silence.user_spoke()

    async def _silent(self, message: str) -> None:
        self.silence.reply_requested()
        await self.recorder.add_user_turn(message, SILENCE)


def silences(messages: list[dict]) -> list[tuple]:
    return [(m["role"], m["content"], m["kind"]) for m in messages]


async def test_a_silence_is_answered_and_stored_until_the_user_speaks(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Hello."], ["Still there?"], ["Hello?"], ["Anyone?"], ["Ah, there you are."]]
    async with SilentCall(store, session, [], replies, silence=0.3) as call:
        await call.say("Hi.")
        await call.wait_for_messages(2 + 2 * MAX_SILENCES_IN_A_ROW)
        await asyncio.sleep(0.6)  # no more after the third
        assert len(await store.messages(session["id"])) == 8
        await call.say("Sorry, I was away.")
        messages = await call.wait_for_messages(10)

    s = ("user", DEFAULT_SILENCE_MESSAGE, SILENCE)
    assert silences(messages) == [
        ("user", "Hi.", None),
        ("assistant", "Hello.", None),
        s,
        ("assistant", "Still there?", None),
        s,
        ("assistant", "Hello?", None),
        s,
        ("assistant", "Anyone?", None),
        ("user", "Sorry, I was away.", None),
        ("assistant", "Ah, there you are.", None),
    ]
    # The model saw each silence as a user message, and later turns still see it.
    second, last = call.ollama.requests[1], call.ollama.requests[-1]
    assert second["messages"][-1] == {"role": "user", "content": DEFAULT_SILENCE_MESSAGE}
    assert [m["content"] for m in last["messages"]] == [m["content"] for m in messages[:-1]]
    assert (await store.get_session(session["id"]))["title"] == "Ah, there you are."


async def test_speaking_before_the_time_is_up_sends_no_silence(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with SilentCall(store, session, [], [["One."], ["Two."]], silence=0.6) as call:
        await call.say("First.")
        await call.wait_for_messages(2)
        await asyncio.sleep(0.3)
        await call.say("Second.")
        messages = await call.wait_for_messages(4)
        await asyncio.sleep(0.2)
    assert [m["kind"] for m in messages] == [None] * 4
    assert len(call.ollama.requests) == 2


async def test_no_silence_while_the_reply_is_awaited(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    thinking = asyncio.Event()
    replies = [[thinking, "Done thinking."], ["Hm?"]]
    async with SilentCall(store, session, [], replies, silence=0.2) as call:
        await call.say("Think hard.")
        await asyncio.sleep(0.5)
        assert len(call.ollama.requests) == 1
        thinking.set()
        messages = await call.wait_for_messages(4)
    assert [m["kind"] for m in messages] == [None, None, SILENCE, None]


async def test_turning_the_timer_on_mid_call_applies_while_the_bot_waits(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with SilentCall(store, session, [], [["One."], ["Two."]], silence=0) as call:
        await call.say("First.")
        await call.wait_for_messages(2)
        await asyncio.sleep(0.3)
        call.silence.set_seconds(0.2)
        messages = await call.wait_for_messages(4)
    assert [m["kind"] for m in messages] == [None, None, SILENCE, None]


async def test_a_silence_is_folded_like_any_message(store):
    """With 15 characters counted for each message, the four messages up to the reply
    to the silence take 121 of a 140 budget, the next exchange 39 more, and of the two
    cuts that leave a user message first and are as close to half of the 160, the one
    that folds more folds those four."""
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    folded: list[list[dict]] = []

    async def summarise(previous: str, messages: list[dict]) -> str:
        folded.append(messages)
        return "S1"

    replies = [["Hello."], ["Still there?"], ["Good."], ["Mm?"], ["Mm?"], ["Mm?"]]
    async with SilentCall(
        store, session, [], replies, silence=0.5, summarise=summarise, budget=140
    ) as call:
        await call.say("Hi.")
        await call.wait_for_messages(4)
        await call.say("Yes.")  # before the next silence
        await call.wait_for_messages(6)

        async def switched() -> bool:
            return any(m.get("state") == "switched" for m in call.told)

        await eventually(switched)
        await call.wait_for_messages(8)  # the next silence, and its reply

    (messages,) = folded
    assert [(m["content"], m["kind"]) for m in messages] == [
        ("Hi.", None),
        ("Hello.", None),
        (DEFAULT_SILENCE_MESSAGE, SILENCE),
        ("Still there?", None),
    ]
    # The call's context held the silence as it was stored, so the switch was made,
    # and the request after it starts with what was not folded.
    assert [m["content"] for m in call.ollama.requests[3]["messages"]] == [
        "Yes.",
        "Good.",
        DEFAULT_SILENCE_MESSAGE,
    ]


async def test_an_own_message_is_what_the_model_gets_and_what_is_kept(store):
    """The session's text goes to the model and is stored as it was sent; a new text
    goes the next time, and the history keeps what the model saw before. Whatever the
    text, it is a silence: never the title."""
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Once upon a time."], ["There was a fox."], ["It ran."], ["The end."]]
    async with SilentCall(store, session, [], replies, silence=0.3, message=OWN) as call:
        await call.say("Tell me a story.")
        await call.wait_for_messages(4)
        call.silence.message = "Say how it ends."
        messages = await call.wait_for_messages(6)
        await call.say("Thanks.")
        messages = await call.wait_for_messages(8)

    assert silences(messages) == [
        ("user", "Tell me a story.", None),
        ("assistant", "Once upon a time.", None),
        ("user", OWN, SILENCE),
        ("assistant", "There was a fox.", None),
        ("user", "Say how it ends.", SILENCE),
        ("assistant", "It ran.", None),
        ("user", "Thanks.", None),
        ("assistant", "The end.", None),
    ]
    assert call.ollama.requests[1]["messages"][-1] == {"role": "user", "content": OWN}
    assert call.ollama.requests[2]["messages"][-1] == {
        "role": "user",
        "content": "Say how it ends.",
    }
    # Each silence stays in the history as the model saw it.
    assert [m["content"] for m in call.ollama.requests[-1]["messages"]] == [
        m["content"] for m in messages[:-1]
    ]
    (listed,) = await store.list_sessions()
    assert (listed["title"], listed["message_count"]) == ("The end.", 6)


async def test_after_a_silence_the_next_call_starts_with_the_text_the_last_one_ended_with(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Hello.\n\nHow are", " you?"], ["Still\nthere?"]]
    async with SilentCall(store, session, [], replies, silence=0.3, limit=1) as call:
        await call.say("Hi.")
        messages = await call.wait_for_messages(4)
    assert messages[2]["kind"] == SILENCE
    last = call.ollama.requests[-1]
    assert last["messages"][-1] == {"role": "user", "content": DEFAULT_SILENCE_MESSAGE}
    first = await next_call(store, session)
    assert first["messages"] == [
        *ended_with(last, "Still\nthere?"),
        {"role": "user", "content": "Go on"},
    ]


def test_the_page_offers_exactly_the_allowed_times():
    page = (Path(app_module.__file__).parent / "static" / "index.html").read_text()
    select = page.split('<select id="silence-timeout"', 1)[1].split("</select>", 1)[0]
    values = re.findall(r'<option value="(\d+)">', select)
    assert tuple(map(int, values)) == SILENCE_TIMEOUTS


async def test_a_typed_message_stops_the_timer_and_starts_the_count_again(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["One."], ["Hm?"], ["Two."], ["Hm?"], ["Hm?"]]
    async with SilentCall(store, session, [], replies, silence=0.8, limit=2) as call:
        await call.say("First.")
        await call.wait_for_messages(4)  # one silence: one more and it waits
        await asyncio.sleep(0.4)
        await call.type("Typed, before the time is up.")
        messages = await call.wait_for_messages(10)
        await asyncio.sleep(1.5)  # two silences again, and no more

    assert [(m["role"], m["kind"]) for m in messages] == [
        ("user", None),
        ("assistant", None),
        ("user", SILENCE),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
        ("user", SILENCE),
        ("assistant", None),
        ("user", SILENCE),
        ("assistant", None),
    ]
    assert len(await store.messages(session["id"])) == 10


# -- in the call the bot builds --


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


async def test_the_call_sends_the_sessions_message_and_follows_changes(store, monkeypatch):
    """The changes go the way a PATCH sends them (``ActiveCall.update_settings``) to the
    timer the bot builds, and a silence then stores the text in use."""
    timers: list[SilenceTimer] = []

    class Recorded(SilenceTimer):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            timers.append(self)

    monkeypatch.setattr(bot_module, "SilenceTimer", Recorded)
    session = await store.create_session(
        "m", "v", "Be brief.", ollama_server="ollama.test", silence_timeout=30, silence_message=OWN
    )
    bot = Bot(Config(data_dir=store.path.parent))
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    connection = SmallWebRTCConnection()
    told: list[dict] = []
    connection.send_app_message = lambda message: told.append(message["data"])
    worker, memory = await bot._prepare(connection, upstreams, store, call, tasks)
    (timer,) = timers
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert (timer.seconds, timer.message) == (30, OWN)
        await call.update_settings({"silence_message": None})
        assert timer.message == DEFAULT
        await call.update_settings({"silence_message": "Say\nhow it ends."})
        assert (timer.seconds, timer.message) == (30, "Say how it ends.")
        # The time is up: the page is told, and the text in use is stored.
        timer.seconds = 0
        await timer._count()
        assert {"type": "silence"} in told
        (stored,) = await store.messages(session["id"])
        assert (stored["role"], stored["content"], stored["kind"]) == (
            "user",
            "Say how it ends.",
            SILENCE,
        )
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()
