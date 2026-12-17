"""Speech that gives no words: it asks the model nothing and stores nothing, and a
reply it cut off goes on as the same message; late words still make a turn."""

import asyncio

import pytest
from test_pipeline import SENTENCE_SECONDS, Call, eventually, starts_with, summary
from test_silence import SilentCall, silences

from voicedm.replies import continued, joined, restarted, resume_point
from voicedm.storage import SILENCE, Storage
from voicedm.unheard import MAX_RESUMES_IN_A_ROW


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


async def told(call: Call, count: int) -> None:
    """Wait until the call has told the page of ``count`` turns without words."""

    async def enough() -> bool:
        return len(call.unheard) >= count

    await eventually(enough)


async def finished(store: Storage, session_id: int) -> bool:
    """Whether the last stored message is a reply that is not marked interrupted."""
    messages = await store.messages(session_id)
    return messages[-1]["role"] == "assistant" and not messages[-1]["interrupted"]


async def speaking(call: Call) -> None:
    async def started() -> bool:
        return bool(call.tts_requests)

    await eventually(started)


HISTORY = [
    {"id": 1, "role": "user", "content": "Hello"},
    {"id": 2, "role": "assistant", "content": "Hi there."},
]
# The model's own spacing, and a reply that stalls in its fourth sentence.
CUT_REPLY = ["Well.", "\n\nThe first", " sentence.", "\nThe second", " sentence.", " The"]
SPOKEN_TEXT = "Well.\n\nThe first sentence.\nThe second sentence."


async def test_speech_without_words_while_the_bot_waits_asks_nothing(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with Call(store, session, HISTORY, [["Hello again."]]) as call:
        await call.say("Hi")
        await call.wait_for_messages(2)
        start = asyncio.get_running_loop().time()
        await call.noise()
        await told(call, 1)
        # Ended by the pause after the speech, not Pipecat's five seconds without it.
        assert asyncio.get_running_loop().time() - start < 1.0
        await asyncio.sleep(0.2)
        messages = await store.messages(session["id"])
    assert call.unheard == [False]
    assert len(call.ollama.requests) == 1
    assert [m["content"] for m in messages] == ["Hi", "Hello again."]


@pytest.mark.parametrize("history", [[], HISTORY], ids=["new session", "earlier call"])
async def test_speech_without_words_at_the_start_of_a_call_asks_nothing(store, history):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    async with Call(store, session, history, []) as call:
        await call.noise()
        await told(call, 1)
        await asyncio.sleep(0.2)
    assert call.unheard == [False]
    assert call.ollama.requests == []
    assert len(await store.messages(session["id"])) == 0


async def test_a_reply_cut_off_by_speech_without_words_goes_on(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    rest = ["The third", " sentence.", "\n\nThe end."]
    replies = [[*CUT_REPLY, hold, " third."], rest, ["You're welcome."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        await speaking(call)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        await call.noise()
        await told(call, 1)
        await call.wait_for_messages(2)
        await eventually(lambda: finished(store, session["id"]))
        await call.say("Thanks")
        messages = await call.wait_for_messages(4)
    assert call.unheard == [True]
    first, second, third = call.ollama.requests
    # The same request again, ending with the reply as far as it was spoken, exactly
    # as written, and the space the model wrote after it: Ollama continues it.
    assert starts_with(second, first)
    assert second["messages"][len(first["messages"]) :] == [
        {"role": "assistant", "content": SPOKEN_TEXT + " "}
    ]
    # Then one reply, as the model wrote it, and nothing in between.
    n = len(first["messages"])
    assert third["messages"][:n] == first["messages"]
    assert third["messages"][n:] == [
        {"role": "assistant", "content": SPOKEN_TEXT + " " + "".join(rest)},
        {"role": "user", "content": "Thanks"},
    ]
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        (
            "assistant",
            "Well. The first sentence. The second sentence. The third sentence. The end.",
            "model-a",
            False,
        ),
        ("user", "Thanks", None, False),
        ("assistant", "You're welcome.", "model-a", False),
    ]


async def test_a_reply_that_goes_on_stays_cut_off_when_the_client_leaves(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    replies = [[*CUT_REPLY, hold, " third."], ["The third", " sentence.", "\n\nThe end."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        await speaking(call)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        await call.noise()
        await told(call, 1)

        async def going_on() -> bool:
            return len(call.ollama.streams) == 2 and call.ollama.streams[1].finished

        await eventually(going_on)
        call.output.gone = True  # hung up before any of the rest was played
        await asyncio.sleep(3 * SENTENCE_SECONDS)
        messages = await store.messages(session["id"])
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        ("assistant", "Well. The first sentence. The second sentence.", "model-a", True),
    ]


async def test_a_reply_cut_off_before_anything_was_spoken_is_asked_for_again(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set: the first sentence is never finished
    replies = [["Let me", hold], ["Here it is."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")

        async def asked() -> bool:
            return len(call.ollama.requests) == 1

        await eventually(asked)
        await asyncio.sleep(0.1)
        await call.noise()
        messages = await call.wait_for_messages(2)
    assert call.unheard == [True]
    first, second = call.ollama.requests
    assert second["messages"] == first["messages"]
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        ("assistant", "Here it is.", "model-a", False),
    ]


async def test_the_turn_waits_for_the_transcription_and_late_words_are_a_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    replies = [[*CUT_REPLY, hold], ["Of course."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        await speaking(call)
        await asyncio.sleep(1.5 * SENTENCE_SECONDS)
        noise = asyncio.create_task(call.noise(transcribed_after=0.5, words="Wait"))
        await asyncio.sleep(0.4)
        # The pause has passed, but the transcription is still on its way.
        assert len(call.ollama.requests) == 1
        await noise
        messages = await call.wait_for_messages(4)
    assert call.unheard == []
    first, second = call.ollama.requests
    assert second["messages"][len(first["messages"]) :] == [
        {"role": "assistant", "content": "Well."},
        {"role": "user", "content": "Wait"},
    ]
    assert [m["interrupted"] for m in messages] == [False, True, False, False]


async def test_a_reply_that_goes_on_can_be_cut_off_again(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    replies = [[*CUT_REPLY, hold], ["The third sentence.", " The fourth", hold], ["Right."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        await speaking(call)
        await asyncio.sleep(1.5 * SENTENCE_SECONDS)  # "Well." has been played
        await call.noise()

        async def continuing() -> bool:
            return len(call.ollama.requests) == 2

        await eventually(continuing)
        await asyncio.sleep(1.5 * SENTENCE_SECONDS)
        await call.say("Stop")
        messages = await call.wait_for_messages(4)
    first, second, third = call.ollama.requests
    n = len(first["messages"])
    assert second["messages"][n:] == [{"role": "assistant", "content": "Well.\n\n"}]
    assert third["messages"][n:] == [
        {"role": "assistant", "content": "Well.\n\nThe third sentence."},
        {"role": "user", "content": "Stop"},
    ]
    assert summary(messages[1:3]) == [
        ("assistant", "Well. The third sentence.", "model-a", True),
        ("user", "Stop", None, False),
    ]


async def test_a_model_that_starts_the_reply_over_replaces_it(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    again = ["Well.", "\n\nThe first sentence.", "\nThe second sentence.", " The end."]
    replies = [[*CUT_REPLY, hold], again, ["Bye."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        await speaking(call)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)
        await call.noise()
        await told(call, 1)
        await call.wait_for_messages(2)
        await eventually(lambda: finished(store, session["id"]))
        await call.say("Bye")
        messages = await call.wait_for_messages(4)
    third = call.ollama.requests[2]
    n = len(call.ollama.requests[0]["messages"])
    assert third["messages"][n] == {"role": "assistant", "content": "".join(again)}
    assert messages[1]["content"] == "Well. The first sentence. The second sentence. The end."
    assert not messages[1]["interrupted"]


async def test_only_so_many_replies_go_on_in_a_row(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set: nothing is ever spoken
    replies = [["Let me", hold] for _ in range(MAX_RESUMES_IN_A_ROW + 1)]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("Tell me a story")
        for n in range(1, MAX_RESUMES_IN_A_ROW + 2):

            async def asked(n=n) -> bool:
                return len(call.ollama.requests) == n

            await eventually(asked)
            await asyncio.sleep(0.1)
            await call.noise()
            await told(call, n)
        await asyncio.sleep(0.2)
    assert call.unheard == [True] * MAX_RESUMES_IN_A_ROW + [False]
    assert len(call.ollama.requests) == MAX_RESUMES_IN_A_ROW + 1


async def test_speech_without_words_restarts_the_silence_timer_and_is_not_answered(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Hello."], ["Still there?"]]
    async with SilentCall(store, session, [], replies, silence=0.6) as call:
        await call.say("Hi.")
        await call.wait_for_messages(2)
        await asyncio.sleep(0.4)
        await call.noise()
        await told(call, 1)
        # The timer counts again from nothing once the speech has ended.
        await asyncio.sleep(0.4)
        assert len(call.ollama.requests) == 1
        messages = await call.wait_for_messages(4)
    assert silences(messages) == [
        ("user", "Hi.", None),
        ("assistant", "Hello.", None),
        ("user", "[The user has said nothing for a while.]", SILENCE),
        ("assistant", "Still there?", None),
    ]
    assert call.unheard == [False]


async def test_a_reply_goes_on_from_the_start_of_the_cut_sentence(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    # The voice gets the opening quote of the second sentence with the first.
    replies = [["He nods.", ' "Go', ' now," he', " says.", hold], ['"Go now," he says.'], ["Ok."]]
    async with Call(store, session, HISTORY, replies) as call:
        await call.say("What does he say?")
        await speaking(call)
        await asyncio.sleep(1.5 * SENTENCE_SECONDS)
        await call.noise()
        await call.wait_for_messages(2)
        await eventually(lambda: finished(store, session["id"]))
        await call.say("Ok")
        messages = await call.wait_for_messages(4)
    first, second, third = call.ollama.requests
    n = len(first["messages"])
    assert second["messages"][n:] == [{"role": "assistant", "content": "He nods. "}]
    assert third["messages"][n] == {"role": "assistant", "content": 'He nods. "Go now," he says.'}
    assert messages[1]["content"] == 'He nods. "Go now," he says.'


@pytest.mark.parametrize(
    ("spoken", "point"),
    [
        ('He nods. "', "He nods. "),
        ("He nods.\n\n*", "He nods.\n\n"),
        ("He nods.", "He nods."),
        ('"Go."', '"Go."'),
        ("*She smiles.*", "*She smiles.*"),
        ('"', '"'),
    ],
)
def test_the_resume_point_leaves_out_the_start_of_the_cut_sentence(spoken, point):
    assert resume_point(spoken) == point


@pytest.mark.parametrize(
    ("before", "after", "over"),
    [
        ("Well. The first sentence.", " The second.", False),
        ("Well. The first sentence.", "Well.\n\nThe first sentence. The second.", True),
        (
            "A much longer first sentence that goes on and on. Then",
            "A much longer first sentence that goes on and on. Something else.",
            True,
        ),
        ("Well.", "Well, then.", False),
        ("", "Hello.", False),
    ],
)
def test_starting_over_is_told_from_going_on(before, after, over):
    assert restarted(before, after) is over
    assert continued(before, after) == (after if over else joined(before, after))


# Seen from OpenRouter models asked to go on with "Once upon a time there was a small
# grey cat named Miso. She lived above a bakery,": a plain model, a reasoning model with
# reasoning off, and a model that always reasons, which told the story over.
MISO = "Once upon a time there was a small grey cat named Miso. She lived above a bakery,"
MISO_RETOLD = (
    "Once to the left of the bakery, a small grey cat named Miso watched the bread come "
    "out of the oven."
)

# Seen from a model that always reasons, asked to go on with a story cut after its
# third sentence: it told it over with another name.
OWL = (
    "In a quiet old library, there lived an owl named Hoot. Every night, Hoot would "
    "perch on the top shelf and watch over the silent stacks. He loved the scent of old "
    "paper and the rustle of turning pages."
)
OWL_RETOLD = (
    "In a quiet, ancient library, an owl named Orion perched on the highest shelf and "
    "watched over the rows of books."
)


@pytest.mark.parametrize(
    ("before", "after", "together"),
    [
        (MISO, " and every morning she woke up.", MISO + " and every morning she woke up."),
        (MISO, "and every morning she woke up.", MISO + " and every morning she woke up."),
        (MISO + " ", " and every morning", MISO + " and every morning"),
        (MISO + " ", "and every morning", MISO + " and every morning"),
        (MISO, ", and every morning", MISO + ", and every morning"),
        ("He nods.", "\n\nShe smiles.", "He nods.\n\nShe smiles."),
        ("He nods.\n\n", " She smiles.", "He nods.\n\nShe smiles."),
        ("He nods. ", "\n\nShe smiles.", "He nods.\n\nShe smiles."),
    ],
)
def test_a_continuation_joins_with_one_gap(before, after, together):
    assert continued(before, after) == together


@pytest.mark.parametrize(
    ("before", "after", "over"),
    [
        (MISO, MISO_RETOLD, True),
        (MISO + " ", MISO_RETOLD, True),
        # Going on, with the same things named again: not a new beginning.
        (MISO, "and every morning a small grey cat named Miso woke up.", False),
        (MISO + " ", "Once a day, Miso went down to the shop.", False),
        (MISO + " ", "Every morning, the small grey cat named Miso woke up.", False),
        ("Once upon a time.", "Once upon a time.", True),
        (OWL, OWL_RETOLD, True),
        (OWL + " ", OWL_RETOLD, True),
        # The same first words once more, but going on.
        (OWL + " ", "In a quiet corner, he found a book nobody had opened.", False),
        (OWL + " ", "In the morning, the owl named Hoot slept.", False),
    ],
)
def test_telling_the_reply_over_in_other_words_counts_as_starting_over(before, after, over):
    assert restarted(before, after) is over
    assert continued(before, after) == (after if over else joined(before, after))
