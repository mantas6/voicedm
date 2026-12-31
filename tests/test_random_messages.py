"""Random messages: which one is drawn (with the randomness given), how the groups are
checked, stored and changed through the API, where the message goes in the request and
what is stored of it, that later turns and calls send it byte for byte, and what leaves
it out (titles, counts, names) or keeps it with the words it went with (compaction)."""

import asyncio
import json
import random
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fakes import FakeBot, fake_upstreams
from fastapi.testclient import TestClient
from pipecat.frames.frames import VADUserStartedSpeakingFrame
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.workers.runner import WorkerRunner
from test_pipeline import (
    STALLING_REPLY,
    Call,
    eventually,
    into_second_sentence,
    next_call,
    starts_with,
)
from test_tool_calls import calls as tool_calls

from voicedm import storage
from voicedm.app import ActiveCall, create_app, prune_sessions
from voicedm.bot import Bot
from voicedm.config import Config
from voicedm.memory import (
    build_context,
    cuttable,
    fold_count,
    fold_plan,
    fold_within,
    keep_cut,
    live_prefix,
    transcript,
)
from voicedm.naming import enough_to_name
from voicedm.photos import wrap
from voicedm.random_messages import (
    AFTER,
    BEFORE,
    GROUP_NAME_LENGTH,
    MAX_GROUPS,
    MAX_MESSAGES,
    MESSAGE_LENGTH,
    Drawn,
    Group,
    GroupInvalid,
    check_group,
    draw,
    pick,
)
from voicedm.silence import DEFAULT_SILENCE_MESSAGE
from voicedm.storage import MIGRATIONS, PHOTO, RANDOM, SILENCE, GroupNameTaken, Storage, migrate
from voicedm.tools import Tool, ToolSet
from voicedm.upstream import Upstreams

CONFIG = Config(ollama_urls=("http://ollama.test",), chatterbox_urls=("http://tts.test",))
EVENT = "[Something unexpected happens.]"
TIMEOUT = 5.0


class Rolls:
    """The randomness as given: each group's roll in percent, in order, and which of
    the things to choose from is taken (the first one when nothing is said)."""

    def __init__(self, *percent: float, choices: tuple[int, ...] = ()) -> None:
        self.percent = list(percent)
        self.choices = list(choices)
        self.chosen_from: list[list] = []

    def random(self) -> float:
        return self.percent.pop(0) / 100

    def choice(self, options):
        self.chosen_from.append(list(options))
        return options[self.choices.pop(0) if self.choices else 0]


class Always:
    """Every roll hits; the first of anything is taken. ``rolls`` counts them."""

    def __init__(self) -> None:
        self.rolls = 0

    def random(self) -> float:
        self.rolls += 1
        return 0.0

    def choice(self, options):
        return options[0]


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


async def with_group(store: Storage, placement: str = BEFORE, *texts: str, **fields) -> Group:
    """The feature on, with one group that always comes up."""
    await store.set_app_settings(random_messages=True, random_placement=placement)
    group = {"name": "Surprises", "chance": 100, "messages": list(texts or (EVENT,)), **fields}
    return await store.create_random_group(check_group(group))


# -- which one is drawn --

A = Group("A", 10, ("a1", "a2"))
B = Group("B", 50, ("b1",))
C = Group("C", 90, ("c1", "c2", "c3"))


def test_nothing_is_picked_when_no_group_hits():
    rng = Rolls(10, 50, 90)  # a roll as high as the chance does not hit
    assert pick([A, B, C], rng) is None
    assert rng.percent == [] and rng.chosen_from == []


def test_the_group_that_hits_gives_one_of_its_messages():
    rng = Rolls(10, 50, 89.9, choices=(2,))
    assert pick([A, B, C], rng) == (C, "c3")
    # Every group was rolled, and only a message was left to choose.
    assert rng.percent == [] and rng.chosen_from == [["c1", "c2", "c3"]]


def test_of_several_groups_that_hit_one_is_picked_then_its_message():
    rng = Rolls(9.9, 70, 0, choices=(1, 1))
    assert pick([A, B, C], rng) == (C, "c2")
    assert rng.chosen_from == [[A, C], ["c1", "c2", "c3"]]


def test_groups_that_are_off_or_empty_are_not_rolled():
    off, empty = Group("Off", 100, ("x",), enabled=False), Group("Empty", 100)
    rng = Rolls(0)
    assert pick([off, empty, B], rng) == (B, "b1")
    assert rng.percent == []
    assert pick([off, empty], Rolls()) is None
    assert pick([], Rolls()) is None


def test_a_chance_of_0_never_hits_and_100_always_does():
    never, always = Group("Never", 0, ("n",)), Group("Always", 100, ("y",))
    rng = random.Random(1)
    assert all(pick([never, always], rng) == (always, "y") for _ in range(500))


def test_real_randomness_comes_out_at_the_chance_and_evenly_between_groups():
    rng = random.Random(7)
    a, b = Group("A", 20, ("a1", "a2")), Group("B", 20, ("b1",))
    drawn = [pick([a, b], rng) for _ in range(20000)]
    hits = [d for d in drawn if d]
    assert abs(len(hits) / 20000 - 0.36) < 0.02  # 1 - 0.8 * 0.8
    assert abs(sum(g is a for g, _ in hits) / len(hits) - 0.5) < 0.03
    from_a = [text for g, text in hits if g is a]
    assert abs(from_a.count("a1") / len(from_a) - 0.5) < 0.04


async def test_drawing_follows_the_settings_as_they_are(store):
    assert await draw(store, Rolls()) is None  # off by default: nothing is rolled
    group = await with_group(store, BEFORE)
    assert await draw(store, Rolls(0)) == Drawn(EVENT, "Surprises", BEFORE)
    await store.set_app_settings(random_placement=AFTER)
    assert (await draw(store, Rolls(0))).placement == AFTER
    await store.update_random_group(check_group({"enabled": False}, group))
    assert await draw(store, Rolls()) is None
    await store.update_random_group(group)
    await store.set_app_settings(random_messages=False)
    assert await draw(store, Rolls()) is None


async def test_settings_that_cannot_be_read_cost_only_the_random_message():
    class Broken:
        async def random_messages(self):
            raise sqlite3.OperationalError("disk I/O error")

    assert await draw(Broken(), Rolls()) is None


# -- a group as it can be saved --


def test_a_group_is_tidied():
    group = check_group(
        {"name": "  Big\nsurprises ", "chance": 5, "messages": [" a\n b ", "", " "]}
    )
    assert group == Group("Big surprises", 5, ("a b",), True)
    changed = check_group({"chance": 0, "enabled": False}, group)
    assert changed == Group("Big surprises", 0, ("a b",), False)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": " "}, "The name is needed."),
        ({"name": 5}, "The name must be text."),
        ({"name": "x" * (GROUP_NAME_LENGTH + 1)}, "The name is too long: at most 100 characters."),
        *(
            ({"chance": chance}, "The chance must be a whole number from 0 to 100.")
            for chance in (-1, 101, 2.5, "10", None, True)
        ),
        ({"messages": []}, "A group needs at least one message."),
        ({"messages": ["", "  "]}, "A group needs at least one message."),
        ({"messages": "x"}, "The messages must be a list of texts."),
        ({"messages": [1]}, "The messages must be a list of texts."),
        ({"messages": ["x"] * (MAX_MESSAGES + 1)}, "A group can have at most 100 messages."),
        (
            {"messages": ["x" * (MESSAGE_LENGTH + 1)]},
            "A message is too long: at most 2000 characters.",
        ),
        ({"enabled": "yes"}, "Whether the group is on must be true or false."),
    ],
)
def test_a_group_that_cannot_be_saved_is_refused_in_plain_words(fields, message):
    good = {"name": "A", "chance": 10, "messages": ["x"]}
    with pytest.raises(GroupInvalid) as new:
        check_group({**good, **fields})
    with pytest.raises(GroupInvalid) as changed:
        check_group(fields, check_group(good))
    assert new.value.message == changed.value.message == message


@pytest.mark.parametrize("missing", ["name", "chance", "messages"])
def test_a_new_group_needs_its_fields(missing):
    fields = {"name": "A", "chance": 10, "messages": ["x"]}
    del fields[missing]
    with pytest.raises(GroupInvalid, match=missing):
        check_group(fields)


# -- storing it --


async def test_an_older_database_gets_the_feature_off_and_its_messages_unchanged(
    tmp_path, monkeypatch
):
    at = next(i for i, m in enumerate(MIGRATIONS) if "CREATE TABLE random_groups" in m)
    path = tmp_path / "test.db"
    conn = sqlite3.connect(path, isolation_level=None)
    monkeypatch.setattr(storage, "MIGRATIONS", MIGRATIONS[:at])
    assert migrate(conn) == at
    conn.execute(
        "INSERT INTO sessions (created_at, updated_at, model, voice, system_prompt)"
        " VALUES ('c', 'u', 'm', 'v', 'Be brief.')"
    )
    conn.execute(
        "INSERT INTO messages (session_id, role, content, created_at) VALUES (1, 'user', 'Hi', 'c')"
    )
    conn.execute("UPDATE app_settings SET tools = 0")
    conn.close()
    monkeypatch.undo()

    s = Storage(path)
    assert s.version == len(MIGRATIONS)
    assert await s.app_settings() == {
        "name_sessions": True,
        "tools": False,
        "random_messages": False,
        "random_placement": BEFORE,
    }
    assert await s.list_random_groups() == [] and await s.random_messages() is None
    (message,) = await s.messages(1)
    assert (message["content"], message["kind"], message["random_group"]) == ("Hi", None, None)
    assert (await s.get_session(1))["title"] == "Hi"
    s.close()


async def test_groups_are_stored_listed_by_name_changed_and_deleted(tmp_path):
    path = tmp_path / "test.db"
    s = Storage(path)
    late = await s.create_random_group(Group("weather", 5, ("Rain.", "Fog “again”.")))
    early = await s.create_random_group(Group("Doors", 100, ("A knock.",), enabled=False))
    with pytest.raises(GroupNameTaken):
        await s.create_random_group(Group("WEATHER", 1, ("x",)))
    with pytest.raises(GroupNameTaken):
        await s.update_random_group(Group("doors", 1, ("x",), id=late.id))
    assert await s.create_random_group(Group("More", 1, ("x",)), limit=2) is None
    s.close()

    s = Storage(path)
    assert await s.list_random_groups() == [early, late]
    changed = await s.update_random_group(Group("Weather", 0, ("Snow.",), False, late.id))
    assert await s.get_random_group(late.id) == changed == Group("Weather", 0, ("Snow.",), False, 1)
    assert await s.delete_random_group(late.id) is True
    assert await s.delete_random_group(late.id) is False
    assert await s.update_random_group(changed) is None
    assert await s.get_random_group(late.id) is None
    s.close()


async def test_a_random_message_is_never_the_title_or_counted(store):
    sid = (await store.create_session("m", "v", "p"))["id"]
    rows = [
        {"role": "user", "content": "Open the door."},
        {"role": "user", "content": EVENT, "kind": RANDOM, "random_group": "Surprises"},
    ]
    saved = await store.add_messages(sid, rows)
    assert [(m["kind"], m["random_group"]) for m in saved] == [
        (None, None),
        (RANDOM, "Surprises"),
    ]
    (listed,) = await store.list_sessions()
    assert (listed["title"], listed["message_count"]) == ("Open the door.", 1)
    # Nor does it keep an unused session from being deleted.
    await store.update_session(sid)
    late = datetime.now(UTC) + timedelta(days=30)
    assert await prune_sessions(store, 14, lambda: None, late, keep_messages=2) == 1


def test_a_random_message_is_not_something_said_when_naming_a_session():
    def said(role: str, kind: str | None = None) -> dict:
        return {"role": role, "content": "x", "kind": kind}

    once = [said("user", RANDOM), said("user"), said("assistant"), said("assistant")]
    assert not enough_to_name(once)
    assert enough_to_name([*once, said("user")])


# -- the API --


def client_for() -> TestClient:
    transport = httpx.MockTransport(fake_upstreams)
    return TestClient(create_app(CONFIG, transport=transport, bot=FakeBot()))


def test_groups_are_added_listed_changed_and_removed_through_the_api():
    with client_for() as client:
        assert client.get("/api/random-groups").json() == []
        body = {"name": "Surprises", "chance": 10, "messages": [EVENT, " A\nknock. "]}
        created = client.post("/api/random-groups", json=body)
        assert created.status_code == 201
        group = created.json()
        assert group == {
            "id": group["id"],
            "name": "Surprises",
            "chance": 10,
            "messages": [EVENT, "A knock."],
            "enabled": True,
        }
        taken = client.post("/api/random-groups", json={**body, "name": "surprises"})
        assert (taken.status_code, taken.json()["detail"]) == (
            409,
            "A group is already called “surprises”.",
        )
        url = f"/api/random-groups/{group['id']}"
        off = client.patch(url, json={"enabled": False}).json()
        assert off == {**group, "enabled": False}
        changed = client.patch(url, json={"chance": 100, "messages": ["Only this."]}).json()
        assert changed == {**off, "chance": 100, "messages": ["Only this."]}
        assert client.get("/api/random-groups").json() == [changed]
        for bad in ({"chance": 101}, {"messages": []}, {"colour": "red"}, [], {"id": 3}):
            refused = client.patch(url, json=bad)
            assert refused.status_code == 422 and isinstance(refused.json()["detail"], str), bad
        assert client.get("/api/random-groups").json() == [changed]
        assert client.delete(url).status_code == 204
        assert client.delete(url).status_code == 404
        assert client.patch(url, json={"chance": 1}).status_code == 404


def test_there_is_a_most_of_groups():
    with client_for() as client:
        body = {"chance": 1, "messages": ["x"]}
        for i in range(MAX_GROUPS):
            made = client.post("/api/random-groups", json={**body, "name": f"Group {i}"})
            assert made.status_code == 201
        more = client.post("/api/random-groups", json={**body, "name": "One more"})
        assert (more.status_code, more.json()["detail"]) == (409, "There can be at most 50 groups.")


def test_the_feature_and_the_placement_are_app_settings():
    with client_for() as client:
        settings = client.get("/api/app-settings").json()
        assert (settings["random_messages"], settings["random_placement"]) == (False, BEFORE)
        on = client.patch("/api/app-settings", json={"random_messages": True}).json()
        assert on == {**settings, "random_messages": True}
        after = client.patch("/api/app-settings", json={"random_placement": AFTER}).json()
        assert after == client.get("/api/app-settings").json() == {**on, "random_placement": AFTER}
        for bad in ({"random_placement": "between"}, {"random_messages": 1}):
            assert client.patch("/api/app-settings", json=bad).status_code == 422
        assert client.get("/api/app-settings").json() == after


# -- in a call --


def kinds(messages: list[dict]) -> list[tuple]:
    return [(m["role"], m["content"], m["kind"]) for m in messages]


def user(content: str) -> dict:
    return {"role": "user", "content": content}


@pytest.mark.parametrize("placement", [BEFORE, AFTER])
async def test_a_random_message_goes_right_beside_the_user_s_and_is_stored_there(store, placement):
    await with_group(store, placement)
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with Call(store, session, [], [["Oh!"], ["Fine."]], rng=Rolls(0, 100)) as call:
        await call.say("Open the  door.")
        await call.wait_for_messages(3)
        await call.say("Go on.")
        messages = await call.wait_for_messages(5)
    pair = [(EVENT, RANDOM), ("Open the door.", None)]
    sent = [user(EVENT), user("Open the  door.")]
    if placement == AFTER:
        pair.reverse()
        sent.reverse()
    first, second = call.ollama.requests
    # One request with both, which gets one reply.
    assert first["messages"] == sent
    assert kinds(messages) == [
        *(("user", text, kind) for text, kind in pair),
        ("assistant", "Oh!", None),
        ("user", "Go on.", None),  # the second roll did not hit
        ("assistant", "Fine.", None),
    ]
    assert [m["random_group"] for m in messages if m["kind"] == RANDOM] == ["Surprises"]
    assert call.drawn == [Drawn(EVENT, "Surprises", placement)]
    # Announced once: both are stored together.
    assert call.saved == 4
    # The next turn's request starts with this one's, byte for byte.
    n = len(first["messages"])
    assert json.dumps(second["messages"][:n]) == json.dumps(first["messages"])
    assert second["messages"][n:] == [{"role": "assistant", "content": "Oh!"}, user("Go on.")]


@pytest.mark.parametrize("placement", [BEFORE, AFTER])
async def test_a_group_changed_or_deleted_leaves_what_was_sent(store, placement):
    group = await with_group(store, placement)
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with Call(store, session, [], [["Oh!"], ["Ah."]], rng=Always()) as call:
        await call.say("Hello.")
        await call.wait_for_messages(3)
        await store.update_random_group(check_group({"messages": ["Rain."], "name": "New"}, group))
        await store.set_app_settings(random_placement=BEFORE if placement == AFTER else AFTER)
        await call.say("And now?")
        await call.wait_for_messages(6)
    first, second = call.ollama.requests
    assert starts_with(second, first)
    new = [user("And now?"), user("Rain.")]
    assert second["messages"][-2:] == (new if placement == BEFORE else new[::-1])
    # A later call, with the group gone, starts with what this one ended with.
    await store.delete_random_group(group.id)
    later = await next_call(store, session)
    assert starts_with(later, second)
    n = len(second["messages"])
    assert later["messages"][n:] == [{"role": "assistant", "content": "Ah."}, user("Go on")]


async def test_a_change_applies_from_the_user_s_next_message(store):
    group = await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [["One."], ["Two."], ["Three."], ["Four."]]
    async with Call(store, session, [], replies, rng=Always()) as call:
        await call.type("First.")
        await call.wait_for_messages(3)
        await store.update_random_group(check_group({"enabled": False}, group))
        await call.type("Second.")
        await call.wait_for_messages(5)
        await store.update_random_group(group)
        await store.set_app_settings(random_messages=False)
        await call.type("Third.")
        await call.wait_for_messages(7)
        await store.set_app_settings(random_messages=True)
        await call.type("Fourth.")
        messages = await call.wait_for_messages(10)
    assert [m["content"] for m in messages if m["role"] == "user"] == [
        EVENT,
        "First.",
        "Second.",
        "Third.",
        EVENT,
        "Fourth.",
    ]


async def test_a_reply_that_uses_a_tool_draws_once(store):
    await with_group(store, AFTER)
    session = await store.create_session("model-a", "Alpha.wav", "")
    look = {"id": "c1", "function": {"index": 0, "name": "look", "arguments": {}}}
    replies = [["Let me see.", tool_calls(look)], ["Nothing there."]]
    rng = Always()
    tools = ToolSet.of([Tool(name="look", url="http://tools.test/look")])
    async with Call(
        store,
        session,
        [],
        replies,
        rng=rng,
        tools=tools,
        tool_server=lambda r: httpx.Response(200, text="dark"),
    ) as call:
        await call.say("Look outside.")
        messages = await call.wait_for_messages(5)
    assert rng.rolls == 1 and len(call.ollama.requests) == 2
    assert [(m["role"], m["kind"]) for m in messages] == [
        ("user", None),
        ("user", RANDOM),
        ("assistant", None),
        ("tool", None),
        ("assistant", None),
    ]
    assert starts_with(call.ollama.requests[1], call.ollama.requests[0])


async def test_a_silence_draws_none(store):
    await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "")
    rng = Always()
    async with Call(store, session, [], [["Still there?"]], rng=rng) as call:
        await call.recorder.add_user_turn(DEFAULT_SILENCE_MESSAGE, SILENCE)
        messages = await call.wait_for_messages(2)
    assert rng.rolls == 0
    assert [m["kind"] for m in messages] == [SILENCE, None]


async def test_a_photo_draws_only_with_words_of_the_user(store):
    await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "")
    photo, second = wrap("A yellow sign."), wrap("A door.", continuous=True)
    rng = Always()
    async with Call(store, session, [], [["A sign."], ["A door."]], rng=rng) as call:
        call.recorder.expect(photo, PHOTO)
        await call.type(photo)
        await call.wait_for_messages(2)
        assert rng.rolls == 0
        call.recorder.expect(second, PHOTO)
        await call.type(second)
        await call.type("What is this?")
        messages = await call.wait_for_messages(5)
    assert rng.rolls == 1
    assert kinds(messages) == [
        ("user", photo, PHOTO),
        ("assistant", "A sign.", None),
        ("user", EVENT, RANDOM),
        ("user", f"{second} What is this?", PHOTO),
        ("assistant", "A door.", None),
    ]


@pytest.mark.parametrize("placement", [BEFORE, AFTER])
async def test_speech_without_words_draws_none_and_the_reply_goes_on(store, placement):
    """Before anything of the reply was spoken, and in the middle of it."""
    await with_group(store, placement)
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set
    stalling = [hold if c == "hold" else c for c in STALLING_REPLY]
    replies = [[hold, "Never."], stalling, ["Second again.", " Done."]]
    rng = Always()
    async with Call(store, session, [], replies, rng=rng) as call:
        await call.say("Tell me a story.")

        async def asked() -> bool:
            return bool(call.ollama.requests)

        await eventually(asked)
        await call.noise()  # the same request again, ending with the user's side
        await into_second_sentence(call)
        await call.noise()
        messages = await call.wait_for_messages(3)

        async def ended() -> bool:
            return "Done." in (await store.messages(session["id"]))[-1]["content"]

        await eventually(ended)
        messages = await store.messages(session["id"])
    assert rng.rolls == 1 and call.unheard == [True, True]
    first, again, resumed = call.ollama.requests
    assert again["messages"] == first["messages"] and len(first["messages"]) == 2
    assert starts_with(resumed, first)
    assert [m["kind"] for m in messages[:2]] == (
        [RANDOM, None] if placement == BEFORE else [None, RANDOM]
    )
    assert len(messages) == 3 and messages[2]["role"] == "assistant"


async def test_interrupted_before_the_reply_each_message_keeps_its_own(store):
    await with_group(store, AFTER)
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set
    async with Call(store, session, [], [[hold], ["Sure."]], rng=Always()) as call:
        await call.say("Tell me a story.")
        await call.wait_for_messages(2)
        await call.say("No, a joke.")
        messages = await call.wait_for_messages(5)
    assert kinds(messages) == [
        ("user", "Tell me a story.", None),
        ("user", EVENT, RANDOM),
        ("user", "No, a joke.", None),
        ("user", EVENT, RANDOM),
        ("assistant", "Sure.", None),
    ]
    assert starts_with(call.ollama.requests[1], call.ollama.requests[0])


async def test_words_left_over_as_the_call_ends_draw_none(store):
    """They are stored, but no request with them gets a reply."""
    await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "")
    rng = Always()
    async with Call(store, session, [], [["Never."]] * 2, rng=rng) as call:
        await call.worker.queue_frame(VADUserStartedSpeakingFrame())
        await call.type("Half a sent")
        await asyncio.sleep(0.2)  # still speaking: the turn is open
    assert rng.rolls == 0 and call.drawn == []
    assert RANDOM not in [m["kind"] for m in await store.messages(session["id"])]


async def test_a_pair_that_cannot_be_stored_leaves_neither(store, monkeypatch):
    await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "")
    add = store.add_messages

    async def broken(session_id, messages, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    async with Call(store, session, [], [["Oh!"], ["Fine."]], rng=Rolls(0, 100)) as call:
        monkeypatch.setattr(store, "add_messages", broken)
        await call.say("Hello.")
        messages = await call.wait_for_messages(1)
        monkeypatch.setattr(store, "add_messages", add)
    assert kinds(messages) == [("assistant", "Oh!", None)]


class FakeWhisper:
    """Stands in for the loaded speech-to-text model; nothing is transcribed here."""


async def test_the_call_the_bot_builds_rolls_with_its_own_randomness(store):
    """A typed message through the bot's own pipeline: the page is told of the random
    message, and both are stored; a photo's description alone rolls nothing."""
    await with_group(store, AFTER)
    session = await store.create_session("m", "v", "", ollama_server="ollama.test")
    rng = Always()
    bot = Bot(Config(data_dir=store.path.parent), rng=rng)
    bot.whisper = FakeWhisper()
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, http
    )
    call = ActiveCall(session["id"])
    tasks: set[asyncio.Task] = set()
    connection = SmallWebRTCConnection()
    told: list[dict] = []
    connection.send_app_message = lambda message: told.append(message.get("data") or {})
    worker, memory = await bot._prepare(connection, upstreams, store, call, tasks)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def on_started(worker, frame) -> None:
        started.set()

    async def stored(count: int) -> bool:
        return len(await store.messages(session["id"])) >= count

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(started.wait(), TIMEOUT)
        photo = wrap("A yellow sign.")
        await call.send_text(photo, PHOTO, photo)
        await eventually(lambda: stored(1))
        assert rng.rolls == 0
        await call.send_text("Open the door.")
        await eventually(lambda: stored(3))
    finally:
        await worker.cancel()
        await asyncio.wait_for(run, TIMEOUT)
        call.detach()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await memory.close()
        await http.aclose()
    assert kinds(await store.messages(session["id"])) == [
        ("user", photo, PHOTO),
        ("user", "Open the door.", None),
        ("user", EVENT, RANDOM),
    ]
    assert [m for m in told if m.get("type") == "random-message"] == [
        {"type": "random-message", "text": EVENT, "group": "Surprises", "placement": AFTER}
    ]


# -- memory --


def chat(*what: str) -> list[dict]:
    """Stored messages: "u" of the user, "a" of the bot, "r" a random one, "s" a
    silence, "t" a tool's result; ten characters each."""
    kind = {"r": RANDOM, "s": SILENCE}
    role = {"a": "assistant", "t": "tool"}
    return [
        {"id": i, "role": role.get(w, "user"), "content": w * 10, "kind": kind.get(w)}
        for i, w in enumerate(what, 1)
    ]


def test_a_random_message_stays_with_the_words_it_went_with():
    before, after = chat(*"uaruarua"), chat(*"uauraura")
    assert [i for i in range(1, 8) if not cuttable(before, i)] == [3, 6]
    assert [i for i in range(1, 8) if not cuttable(after, i)] == [3, 6]
    for messages in (before, after):
        for budget in range(0, 90, 5):
            assert cuttable(messages, fold_count(messages, budget))
        for keep in range(9):
            assert cuttable(messages, keep_cut(messages, keep)), keep
            assert cuttable(messages, fold_plan(messages, 0, keep=keep, now=True)), keep
        for limit in range(0, 90, 5):
            assert cuttable(messages, fold_within(messages, 8, limit))
        # The kept ones start with the user's side of an exchange.
        assert keep_cut(messages, 2) == keep_cut(messages, 3) == 5
    assert cuttable(chat(*"us"), 1) and cuttable(chat(*"uu"), 1)


def test_what_waits_for_its_reply_is_kept_whole():
    for waiting in ("ru", "ur"):
        assert keep_cut(chat(*"ua", *waiting), 0) == 2
        assert keep_cut(chat(*waiting), 0) == 0
    assert keep_cut(chat(*"uarua"), 0) == 5


def test_a_random_message_is_in_the_context_and_the_fold_as_the_model_saw_it():
    stored = [
        {"id": 1, "role": "user", "content": EVENT, "kind": RANDOM, "random_group": "Surprises"},
        {
            "id": 2,
            "role": "user",
            "content": "Hi there.",
            "kind": None,
            "context_text": " Hi  there.",
        },
        {"id": 3, "role": "assistant", "content": "Oh!", "kind": None},
    ]
    live = build_context({"summary_upto": None}, stored)
    assert live == [user(EVENT), user(" Hi  there."), {"role": "assistant", "content": "Oh!"}]
    assert live_prefix(live, stored) == 3
    assert transcript(stored) == f"User: {EVENT}\nUser: Hi there.\nAssistant: Oh!"


async def test_a_random_message_is_folded_with_its_exchange(store):
    """A fold in a call drops the pair together, and the next request goes on from the
    kept messages as they were."""
    await with_group(store)
    session = await store.create_session("model-a", "Alpha.wav", "", compaction_keep=2)
    folded: list[list[dict]] = []

    async def summarise(previous: str, messages: list[dict]) -> str:
        folded.append(messages)
        return "They met."

    replies = [["One."], ["Two."], ["Three."]]
    async with Call(store, session, [], replies, rng=Always(), summarise=summarise) as call:
        for i, text in enumerate(("First.", "Second."), 1):
            await call.say(text)
            await call.wait_for_messages(3 * i)
        await call.memory.wait()  # the look after the turn, which found nothing to do
        assert await call.memory.compact_now() is None
        await call.memory.wait()
        await call.say("Third.")
        await call.wait_for_messages(9)
    assert [[(m["content"], m["kind"]) for m in batch] for batch in folded] == [
        [(EVENT, RANDOM), ("First.", None), ("One.", None)]
    ]
    assert call.ollama.requests[-1]["messages"] == [
        user(EVENT),
        user("Second."),
        {"role": "assistant", "content": "Two."},
        user(EVENT),
        user("Third."),
    ]


# -- the page --


def test_the_page_s_limits_are_the_server_s():
    static = Path(__file__).parent.parent / "src/voicedm/static"
    script, page = (static / "app.js").read_text(), (static / "index.html").read_text()
    row = script.split("function groupMessageRow(", 1)[1].split("\n}\n", 1)[0]
    assert f"maxLength: {MESSAGE_LENGTH}" in row
    field = page.split('<input id="group-name"', 1)[1].split(">", 1)[0]
    assert f'maxlength="{GROUP_NAME_LENGTH}"' in field
