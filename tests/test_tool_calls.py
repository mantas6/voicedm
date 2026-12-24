"""Tools in a call: the model calls them, the server runs them and asks again with
the results, all in one reply; the calls and results are kept in the context and
stored byte for byte, also when the reply is cut off while a tool runs."""

import asyncio
import json

import httpx
import pytest
from test_pipeline import SENTENCE_SECONDS, Call, eventually, starts_with
from test_unheard import CUT_REPLY, HISTORY, speaking, told

from voicedm.memory import build_context
from voicedm.storage import Storage
from voicedm.tools import (
    INTERRUPTED,
    MAX_CALLS_PER_ROUND,
    MAX_TOOL_ROUNDS,
    ROUNDS_USED,
    TOO_MANY_CALLS,
    ToolSet,
    check_tool,
)

WEATHER = check_tool(
    {
        "name": "weather",
        "description": "The weather now in a city.",
        "url": "http://tools.test/weather/{city}",
        "parameters": [{"name": "city", "required": True}],
    }
)
CLOCK = check_tool({"name": "clock", "url": "http://tools.test/clock"})
TOOLS = ToolSet.of([WEATHER, CLOCK])


def call(name: str, arguments: dict, ident: str = "call_1", index: int = 0) -> dict:
    """A tool call as Ollama streams it."""
    return {"id": ident, "function": {"index": index, "name": name, "arguments": arguments}}


def calls(*found: dict) -> dict:
    return {"tool_calls": list(found)}


def weather(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/clock":
        return httpx.Response(200, text="12:00")
    city = request.url.path.rsplit("/", 1)[-1]
    return httpx.Response(200, json={"city": city, "sky": "sunny"})


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


def shape(messages: list[dict]) -> list[tuple]:
    """Stored messages as (role, content, tool calls' names, tool name, outcome)."""
    return [
        (
            m["role"],
            m["content"],
            [c["function"]["name"] for c in m["tool_calls"]] if m["tool_calls"] else None,
            (m["tool"] or {}).get("name"),
            (m["tool"] or {}).get("outcome"),
        )
        for m in messages
    ]


async def test_a_tool_runs_and_the_model_answers_with_its_result(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    oslo = call("weather", {"city": "Oslo"})
    replies = [["Let me check.", calls(oslo)], ["It is sunny in Oslo."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:

        async def spoken_first(request: httpx.Request) -> httpx.Response:
            # The words before the call are spoken while the tool runs, not held back
            # until the model's next words come.
            async def said() -> bool:
                return any(r["input"] == "Let me check." for r in c.tts_requests)

            await eventually(said)
            return weather(request)

        c.tool_server = spoken_first
        await c.say("Weather in Oslo?")
        messages = await c.wait_for_messages(4)
    assert shape(messages) == [
        ("user", "Weather in Oslo?", None, None, None),
        ("assistant", "Let me check.", ["weather"], None, None),
        ("tool", '{"city":"Oslo","sky":"sunny"}', None, "weather", "ok"),
        ("assistant", "It is sunny in Oslo.", None, None, None),
    ]
    assert messages[2]["tool"]["arguments"] == {"city": "Oslo"}
    assert messages[2]["tool"]["status"] == 200
    first, second = c.ollama.requests
    assert first["tools"] == second["tools"] == TOOLS.definitions
    assert second["messages"] == [
        {"role": "user", "content": "Weather in Oslo?"},
        {"role": "assistant", "content": "Let me check.", "tool_calls": [oslo]},
        {
            "role": "tool",
            "content": '{"city":"Oslo","sky":"sunny"}',
            "tool_name": "weather",
            "tool_call_id": "call_1",
        },
    ]
    (request,) = c.tool_requests
    assert (request.method, str(request.url)) == ("GET", "http://tools.test/weather/Oslo")
    # The page hears of the tool in order with the reply's text.
    seen = [m if isinstance(m, tuple) else (m["type"], m["state"]) for m in c.page.seen]
    assert seen == [
        ("text", "Let me check."),
        ("tool", "running"),
        ("tool", "done"),
        ("text", "It is sunny in Oslo."),
    ]
    done = c.page.seen[2]
    assert done["name"] == "weather"
    assert done["arguments"] == {"city": "Oslo"}
    assert done["result"] == '{"city":"Oslo","sky":"sunny"}'
    assert done["outcome"] == "ok"


async def test_later_turns_and_calls_send_the_calls_and_results_byte_for_byte(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    # Arguments in the model's own order, and a number with a fraction.
    found = call("weather", {"days": 2.0, "city": "Zürich"})
    replies = [[calls(found)], ["Sunny.", " Anything else?"], ["Bye."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Weather in Zürich?")
        await c.wait_for_messages(4)
        await c.say("No")
        await c.wait_for_messages(6)
    second, third = c.ollama.requests[1:]
    sent = json.dumps(second["messages"], ensure_ascii=False)
    assert json.dumps(third["messages"][: len(second["messages"])], ensure_ascii=False) == sent
    assert third["tools"] == second["tools"]

    # The next call starts with the same bytes, from storage.
    history = await store.messages(session["id"])
    async with Call(store, session, history, [["Hello again."]], tools=TOOLS) as c:
        await c.say("Hi")
        await c.wait_for_messages(8)
    (first,) = c.ollama.requests
    n = len(third["messages"])
    assert json.dumps(first["messages"][:n], ensure_ascii=False) == json.dumps(
        third["messages"], ensure_ascii=False
    )
    assert json.dumps(first["tools"]) == json.dumps(third["tools"])
    assert build_context(session, history)[1]["tool_calls"] == [found]
    assert list(build_context(session, history)[1]["tool_calls"][0]["function"]["arguments"]) == [
        "days",
        "city",
    ]


async def test_a_call_without_words_before_it_is_stored_too(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [[calls(call("clock", {}))], ["It is noon."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("What time is it?")
        messages = await c.wait_for_messages(4)
    assert shape(messages) == [
        ("user", "What time is it?", None, None, None),
        ("assistant", "", ["clock"], None, None),
        ("tool", "12:00", None, "clock", "ok"),
        ("assistant", "It is noon.", None, None, None),
    ]
    stored = await store.get_session(session["id"])
    assert stored["title"] == "It is noon."
    assert [s["message_count"] for s in await store.list_sessions()] == [2]


async def test_reasoning_and_tools_go_together(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    await store.update_session(session["id"], reasoning="on")
    session = await store.get_session(session["id"])
    replies = [
        [("think", "The user wants the weather."), calls(call("weather", {"city": "Oslo"}))],
        [("think", "It is sunny."), "Sunny."],
    ]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Weather?")
        messages = await c.wait_for_messages(4)
    assert [r["think"] for r in c.ollama.requests] == [True, True]
    assert all("thinking" not in m for m in c.ollama.requests[1]["messages"])
    assert [m["content"] for m in messages] == ["Weather?", "", messages[2]["content"], "Sunny."]
    assert c.page.counts  # the reasoning was counted, never spoken or stored


async def test_tools_off_or_a_model_without_tools_sends_none(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [["Hi."], ["Hello."]]
    async with Call(store, session, [], replies, tools=lambda: None) as c:
        await c.say("Hi")
        await c.wait_for_messages(2)
    assert c.ollama.requests[0]["tools"] is None
    assert c.notices == []

    caps = ["completion"]
    async with Call(store, session, [], replies[1:], tools=TOOLS, capabilities=caps) as c:
        await c.say("Hi")
        await c.wait_for_messages(4)
    assert c.ollama.requests[0]["tools"] is None
    assert c.notices == [
        "The model “model-a” cannot use tools, so none are sent to it. Pick a model "
        "that can (its details say “tools”) to use them."
    ]


async def test_a_refusal_of_tools_is_sent_again_without_them_and_remembered(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["Hi."], ["Again."]], tools=TOOLS) as c:
        c.ollama.refuse_tools = True
        await c.say("Hi")
        await c.wait_for_messages(2)
        await c.say("Hi again")
        await c.wait_for_messages(4)
    assert [r["tools"] is None for r in c.ollama.requests] == [False, True, True]
    assert len(c.notices) == 1


async def test_a_model_that_can_use_tools_gets_them(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    caps = ["completion", "tools"]
    async with Call(store, session, [], [["Hi."]], tools=TOOLS, capabilities=caps) as c:
        await c.say("Hi")
        await c.wait_for_messages(2)
    assert c.ollama.requests[0]["tools"] == TOOLS.definitions


async def test_a_change_to_the_tools_applies_from_the_next_reply(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    current = [TOOLS]
    async with Call(store, session, [], [["A."], ["B."]], tools=lambda: current[0]) as c:
        await c.say("One")
        await c.wait_for_messages(2)
        current[0] = ToolSet.of([CLOCK])
        await c.say("Two")
        await c.wait_for_messages(4)
    assert [len(r["tools"]) for r in c.ollama.requests] == [2, 1]


async def test_a_tool_s_error_is_a_result_the_model_can_relay(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [[calls(call("weather", {"city": "Atlantis"}))], ["No such city."]]

    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="unknown city")

    async with Call(store, session, [], replies, tools=TOOLS, tool_server=missing) as c:
        await c.say("Weather in Atlantis?")
        messages = await c.wait_for_messages(4)
    assert messages[2]["content"] == (
        "The tool answered with an error: HTTP 404 Not Found: unknown city"
    )
    assert messages[2]["tool"]["outcome"] == "error"


async def test_rounds_are_capped_and_the_model_told(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    rounds = MAX_TOOL_ROUNDS + 2
    replies = [[calls(call("clock", {}, f"call_{i}"))] for i in range(rounds)]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Time?")
        messages = await c.wait_for_messages(1 + 2 * rounds)
        await asyncio.sleep(0.2)
    assert len(c.tool_requests) == MAX_TOOL_ROUNDS
    assert len(c.ollama.requests) == rounds  # none after the calls that were not run
    results = [m["content"] for m in messages if m["role"] == "tool"]
    assert results == ["12:00"] * MAX_TOOL_ROUNDS + [ROUNDS_USED] * 2
    assert c.ollama.requests[-1]["messages"][-1]["content"] == ROUNDS_USED


async def test_calls_beyond_the_limit_unknown_tools_and_repeats_are_answered(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    found = [
        call("weather", {"city": "Oslo"}, "a", 0),
        call("weather", {"city": "Oslo"}, "b", 1),  # the same: run once
        call("nowhere", {}, "c", 2),
        *(call("weather", {"city": f"C{i}"}, f"d{i}", 3 + i) for i in range(MAX_CALLS_PER_ROUND)),
    ]
    replies = [[calls(*found)], ["Done."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Many")
        messages = await c.wait_for_messages(3 + len(found))
    results = [m["content"] for m in messages if m["role"] == "tool"]
    assert len(results) == len(found)
    assert results[0] == results[1] == '{"city":"Oslo","sky":"sunny"}'
    assert results[2] == "There is no tool called “nowhere”."
    assert results[3 : 3 + MAX_CALLS_PER_ROUND - 1] == [
        f'{{"city":"C{i}","sky":"sunny"}}' for i in range(MAX_CALLS_PER_ROUND - 1)
    ]
    assert results[-1] == TOO_MANY_CALLS
    assert len(c.tool_requests) == MAX_CALLS_PER_ROUND


async def test_calls_that_come_apart_in_a_stream_are_one_round(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    first, second = call("clock", {}, "a", 0), call("weather", {"city": "Oslo"}, "b", 1)
    replies = [[calls(first), calls(second)], ["Both done."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Time and weather?")
        messages = await c.wait_for_messages(5)
    assert messages[1]["tool_calls"] == [first, second]
    assert [m["tool"]["id"] for m in messages[2:4]] == ["a", "b"]


async def test_cut_off_while_a_tool_runs_the_call_keeps_a_result(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    release = asyncio.Event()
    answered = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        await release.wait()
        answered.set()
        return httpx.Response(200, text="done")

    replies = [["One moment.", calls(call("clock", {}))], ["Sure, what?"]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=slow) as c:
        await c.say("Time?")
        await eventually(lambda: _sent(c))
        await asyncio.sleep(2 * SENTENCE_SECONDS)  # "One moment." has been played
        await c.say("Actually, something else")
        messages = await c.wait_for_messages(5)
        # The request is not stopped: it may have taken effect. It ends by itself.
        release.set()
        await asyncio.wait_for(answered.wait(), 1)
    assert shape(messages) == [
        ("user", "Time?", None, None, None),
        ("assistant", "One moment.", ["clock"], None, None),
        ("tool", INTERRUPTED, None, "clock", "interrupted"),
        ("user", "Actually, something else", None, None, None),
        ("assistant", "Sure, what?", None, None, None),
    ]
    # The next request has the call and its result, as stored.
    assert c.ollama.requests[1]["messages"][1:3] == [
        build_context(session, messages)[1],
        build_context(session, messages)[2],
    ]


async def _sent(c: Call) -> bool:
    return bool(c.tool_requests)


async def test_a_hang_up_while_a_tool_runs_stores_the_call_with_a_result(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    never = asyncio.Event()

    async def stuck(request: httpx.Request) -> httpx.Response:
        await never.wait()
        return httpx.Response(200, text="late")

    replies = [[calls(call("clock", {}))]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=stuck) as c:
        await c.say("Time?")
        await eventually(lambda: _sent(c))
    messages = await c.wait_for_messages(3)
    assert shape(messages) == [
        ("user", "Time?", None, None, None),
        ("assistant", "", ["clock"], None, None),
        ("tool", INTERRUPTED, None, "clock", "interrupted"),
    ]
    never.set()


async def test_a_reply_cut_off_before_its_calls_came_runs_none(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set: the calls never come
    replies = [["The first sentence.", " The second sentence.", hold, calls(call("clock", {}))]]
    replies.append(["Yes?"])
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Time?")
        await speaking(c)
        await asyncio.sleep(1.5 * SENTENCE_SECONDS)
        await c.say("Wait")
        messages = await c.wait_for_messages(4)
    assert c.tool_requests == []
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert all(m["tool_calls"] is None for m in messages)


async def test_a_cut_off_reply_that_goes_on_with_a_tool_joins_its_message(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    hold = asyncio.Event()  # never set
    found = call("clock", {})
    replies = [[*CUT_REPLY, hold, " third."], [" Let me look.", calls(found)], ["Noon."]]
    async with Call(store, session, HISTORY, replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Tell me a story")
        await speaking(c)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        await c.noise()
        await told(c, 1)
        messages = await c.wait_for_messages(4)

        async def finished() -> bool:
            stored = await store.messages(session["id"])
            return stored[-1]["content"] == "Noon."

        await eventually(finished)
        messages = await store.messages(session["id"])
    first, second, third = c.ollama.requests
    assert starts_with(second, first)
    # The first round joins the reply it went on with, in the request and stored.
    joined = second["messages"][-1]["content"] + " Let me look."
    assert third["messages"][len(first["messages"])] == {
        "role": "assistant",
        "content": joined,
        "tool_calls": [found],
    }
    assert shape(messages) == [
        ("user", "Tell me a story", None, None, None),
        ("assistant", " ".join(joined.split()), ["clock"], None, None),
        ("tool", "12:00", None, "clock", "ok"),
        ("assistant", "Noon.", None, None, None),
    ]
    assert messages[1]["context_text"] == joined


# -- compaction and the requests at the end of the chat --


async def test_a_summary_in_the_chat_sends_the_tools_and_the_calls_as_the_chat_did(store):
    from voicedm.memory import Compaction

    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    oslo = call("weather", {"city": "Oslo"})
    replies = [["Let me check.", calls(oslo)], ["Sunny."], "They asked about Oslo."]
    compaction = Compaction("chat", keep=0, prompt="Sum up.")
    async with Call(
        store,
        session,
        [],
        replies,
        tools=TOOLS,
        tool_server=weather,
        budget=100_000,
        compaction=compaction,
    ) as c:
        await c.say("Weather in Oslo?")
        await c.wait_for_messages(4)
        await asyncio.sleep(0.1)
        await c.memory.wait()  # the fold looked for after the reply: none due
        assert await c.memory.compact_now() is None

        async def switched() -> bool:
            return any(m["state"] == "switched" for m in c.told)

        await eventually(switched)
    reply, summary = c.ollama.requests[1:]
    assert summary["stream"] is False
    assert summary["tools"] == reply["tools"] == TOOLS.definitions
    assert summary["system"] == reply["system"]
    assert summary["messages"] == [
        *reply["messages"],
        {"role": "assistant", "content": "Sunny."},
        {"role": "user", "content": "Sum up."},
    ]
    stored = await store.get_session(session["id"])
    assert stored["summary"] == "They asked about Oslo."
    assert c.context.messages == []


def rows() -> list[dict]:
    """Stored messages of two exchanges that called tools."""
    tc = [call("clock", {})]
    meta = {"name": "clock", "id": "call_1", "arguments": {}, "outcome": "ok"}
    return [
        {"id": 1, "role": "user", "content": "Time?", "tool_calls": None, "tool": None},
        {"id": 2, "role": "assistant", "content": "Looking.", "tool_calls": tc, "tool": None},
        {"id": 3, "role": "tool", "content": "12:00", "tool_calls": None, "tool": meta},
        {"id": 4, "role": "assistant", "content": "Noon.", "tool_calls": None, "tool": None},
        {"id": 5, "role": "user", "content": "And now?", "tool_calls": None, "tool": None},
        {"id": 6, "role": "assistant", "content": "", "tool_calls": tc, "tool": None},
        {"id": 7, "role": "tool", "content": "12:01", "tool_calls": None, "tool": meta},
    ]


def test_a_fold_never_parts_a_call_from_its_result():
    from voicedm.memory import cuttable, fold_count, fold_plan, fold_within, keep_cut

    messages = rows()
    assert [i for i in range(1, 8) if not cuttable(messages, i)] == [2, 6]
    for budget in range(0, 200, 5):
        assert cuttable(messages, fold_count(messages, budget))
        for keep in range(0, 8):
            assert cuttable(messages, fold_plan(messages, budget, keep=keep, now=True))
    # Keeping one would start the kept ones with a result: its call stays with it.
    assert keep_cut(messages, 1) == 4
    assert keep_cut(messages[:3], 1) == 1
    for limit in range(0, 100, 3):
        assert cuttable(messages, fold_within(messages, 6, limit))
    # Only a call and its result: nothing can be folded on its own.
    assert fold_count(messages[1:3], 0) == 0


def test_the_separate_summary_reads_what_the_tools_were_asked_and_answered():
    from voicedm.memory import transcript

    assert transcript(rows()[:4]) == (
        "User: Time?\n"
        "Assistant: Looking.\n"
        "Assistant used the tool clock with {}\n"
        "Tool clock answered: 12:00\n"
        "Assistant: Noon."
    )


def test_the_live_context_is_matched_with_stored_calls_and_results():
    from voicedm.memory import build_context, live_prefix

    stored = rows()
    live = build_context({}, stored)
    assert live_prefix(live, stored[:4]) == 4
    changed = [dict(m) for m in live]
    changed[1]["tool_calls"] = [call("clock", {"zone": "UTC"})]
    assert live_prefix(changed, stored[:4]) is None


async def test_a_summary_without_a_call_sends_the_tools_a_call_would(store):
    from voicedm.memory import compact_session, session_chat_summariser
    from voicedm.ollama_llm import ThinkOption
    from voicedm.upstream import Upstreams

    session = await store.create_session("m", "v", "Be brief.", compaction="chat")
    for row in rows()[:4]:
        fields = {k: row[k] for k in ("role", "content", "tool_calls", "tool")}
        await store.add_messages(session["id"], [fields])
    await store.add_messages(session["id"], [{"role": "user", "content": "Bye"}])
    await store.add_messages(session["id"], [{"role": "assistant", "content": "Bye."}])
    session = await store.get_session(session["id"])
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "S."}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        upstreams = Upstreams({"gpu.test": "http://gpu.test"}, {"tts.test": "http://t"}, client)
        in_chat = session_chat_summariser(
            upstreams,
            session,
            "gpu.test",
            ThinkOption(),
            5,
            context_size=session["context_size"],
            tools=TOOLS.definitions,
        )
        result = await compact_session(store, session, None, in_chat, 1000, asyncio.Event())
    assert result["folded"] == 4
    (body,) = seen
    assert body["tools"] == TOOLS.definitions
    assert body["messages"][1:5] == build_context(session, rows()[:4])


async def test_the_title_request_sends_the_tools_and_never_runs_a_call(store):
    from test_naming import FakeServer, namer_for

    from voicedm.naming import chat_end

    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Let me check.", calls(call("weather", {"city": "Oslo"}))], ["Sunny."]]
    replies += [["Yes."], ["Fine."]]
    async with Call(store, session, [], replies, tools=TOOLS, tool_server=weather) as c:
        await c.say("Weather in Oslo?")
        await c.wait_for_messages(4)
        await c.say("Nice?")
        await c.wait_for_messages(6)
        await c.say("And tomorrow?")
        await c.wait_for_messages(8)
    end = await chat_end(session["id"], c.llm, c.context)
    assert end.tools == TOOLS.definitions
    # The model calls a tool instead of answering with a title: nothing is run.
    answer = {"content": "", "tool_calls": [call("clock", {})]}
    server = FakeServer({"model-a": session["context_size"]}, answer)
    async with namer_for(store, server) as namer:
        assert await namer.name(end) is None
    (body,) = server.chats
    assert body["tools"] == c.ollama.requests[-1]["tools"]
    assert body["messages"][:-1] == [
        {"role": "system", "content": "Be brief."},
        *c.ollama.requests[-1]["messages"],
        {"role": "assistant", "content": "Fine."},
    ]
    assert len(c.tool_requests) == 1  # the call's own, none for the title
