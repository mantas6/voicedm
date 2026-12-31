"""Summary memory: fold boundaries, the starting context, and folding against a real
store with a fake LLM service and summariser."""

import asyncio
import json

import httpx
import pytest
from pipecat.processors.aggregators.llm_context import LLMContext

from voicedm.config import DEFAULT_COMPACTION_PROMPT
from voicedm.memory import (
    ALREADY_RUNNING,
    MESSAGE_OVERHEAD,
    SUMMARY_HEADER,
    CallMemory,
    Compaction,
    EmptySummary,
    MemoryLLMService,
    NotCompacted,
    SummaryFoldFrame,
    apply_fold,
    build_context,
    chat_summariser,
    clean_summary,
    compact_session,
    effective_compaction_prompt,
    failure_reason,
    fold_count,
    fold_plan,
    fold_within,
    keep_cut,
    live_prefix,
    memory_budget,
    ollama_summariser,
    session_chat_summariser,
    session_instruction,
    stored_compaction_prompt,
    summary_instruction,
    summary_request,
    too_little,
)
from voicedm.ollama_llm import ThinkOption
from voicedm.storage import Storage
from voicedm.upstream import UpstreamError, Upstreams


def msgs(*specs: tuple[str, int]) -> list[dict]:
    """Messages with the given roles ("u"/"a") and content lengths."""
    roles = {"u": "user", "a": "assistant"}
    return [
        {"id": i + 1, "role": roles[r], "content": "x" * size, "interrupted": False}
        for i, (r, size) in enumerate(specs)
    ]


# -- where to fold --


def test_no_fold_at_or_under_budget():
    history = msgs(("u", 10), ("a", 10), ("u", 10), ("a", 10))
    assert fold_count(history, 40) == 0
    assert fold_count(history, 39) == 2  # one character over: the older half goes
    assert fold_count([], 1) == 0


def test_folds_the_older_half():
    history = msgs(*[("u", 10), ("a", 10)] * 4)
    assert fold_count(history, 50) == 4


def test_recent_window_starts_with_a_user_message_when_possible():
    # Cutting at 3 (45 of 100 characters) is closest to half but would start the
    # recent window with a reply; cutting at 2 (40) starts it with the user.
    history = msgs(("u", 20), ("a", 20), ("u", 5), ("a", 35), ("u", 20))
    assert fold_count(history, 60) == 2


def test_reply_may_start_the_window_when_nothing_else_fits():
    assert fold_count(msgs(("u", 10), ("a", 100)), 50) == 1


def test_each_message_can_count_extra_characters():
    history = msgs(("u", 10), ("a", 10), ("u", 10), ("a", 10))
    assert fold_count(history, 100, overhead=15) == 0  # 40 + 4 * 15
    assert fold_count(history, 99, overhead=15) == 2


def test_newest_message_always_stays():
    assert fold_count(msgs(("u", 500)), 10) == 0
    assert fold_count(msgs(("u", 5), ("a", 5), ("u", 500)), 10) == 2


def test_adjacent_user_messages_can_be_split():
    # A reply that was never spoken leaves two user messages in a row.
    history = msgs(("u", 20), ("u", 20), ("a", 5), ("u", 10))
    assert fold_count(history, 50) == 1


# -- the budget from the context size --


@pytest.mark.parametrize(
    ("window", "budget"),
    [
        (4096, 9216),
        (8192, 18432),
        (16384, 36864),
        (32768, 73728),
        (65536, 147456),
        (131072, 294912),
    ],
)
def test_budget_is_three_quarters_of_the_window_at_three_characters_a_token(window, budget):
    assert memory_budget(window, "") == budget - MESSAGE_OVERHEAD


def test_the_system_instruction_comes_off_the_budget():
    assert memory_budget(4096, "x" * 1000) == 9216 - 1000 - MESSAGE_OVERHEAD
    # An instruction that leaves less than a quarter of the prompt still gets that.
    assert memory_budget(4096, "x" * 9000) == 9216 // 4


def test_the_default_budget_follows_the_llm_service():
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, None
    )
    llm = MemoryLLMService(
        summary="They like tea.",
        upstreams=upstreams,
        settings=MemoryLLMService.Settings(
            model="m", system_instruction="Be brief.", context_size=8192
        ),
    )
    memory = CallMemory(None, {"id": 1, "summary": "", "summary_upto": None}, None, llm, None)
    instruction = f"Be brief.\n\n{SUMMARY_HEADER}\nThey like tea."
    assert memory.budget() == memory_budget(8192, instruction)
    # Ollama loaded the model with less than asked for: the budget follows that.
    llm.note_loaded_context("m", 8192, 4096)
    assert llm.window == 4096
    assert memory.budget() == memory_budget(4096, instruction)
    # Only for that model and size.
    llm.note_loaded_context("other", 4096, 2048)
    assert llm.window == 4096


# -- the prompt layout --


def test_build_context_starts_after_the_summary():
    history = msgs(("u", 3), ("a", 3), ("u", 3), ("a", 3))
    history[3]["content"] = "   "  # never replayed
    assert build_context({"summary_upto": None}, []) == []
    assert len(build_context({"summary_upto": None}, history)) == 3
    assert build_context({"summary_upto": 1}, history) == [
        {"role": "assistant", "content": "xxx"},
        {"role": "user", "content": "xxx"},
    ]


def test_build_context_takes_the_text_the_context_held_where_it_was_kept():
    history = [
        {"id": 1, "role": "user", "content": "Hi there.", "context_text": " Hi  there."},
        {"id": 2, "role": "assistant", "content": "Well. Yes.", "context_text": "Well.\n\nYes."},
        # Stored before that text was kept, or the same as shown.
        {"id": 3, "role": "user", "content": "And?"},
        {"id": 4, "role": "assistant", "content": "Done.", "context_text": None},
    ]
    assert build_context({"summary_upto": None}, history) == [
        {"role": "user", "content": " Hi  there."},
        {"role": "assistant", "content": "Well.\n\nYes."},
        {"role": "user", "content": "And?"},
        {"role": "assistant", "content": "Done."},
    ]


def test_summary_goes_after_the_system_prompt():
    assert summary_instruction("  ") == ""
    llm = MemoryLLMService(
        summary="They like tea.",
        upstreams=Upstreams(
            {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, None
        ),
        settings=MemoryLLMService.Settings(model="m", system_instruction="Be brief."),
    )
    assert llm.settings.system_instruction == f"Be brief.\n\n{SUMMARY_HEADER}\nThey like tea."
    llm.set_summary("They like coffee now.")
    assert llm.settings.system_instruction.endswith("\nThey like coffee now.")
    assert llm.settings.system_instruction.count(SUMMARY_HEADER) == 1
    llm.set_summary("")
    assert llm.settings.system_instruction == "Be brief."


def test_summary_request_marks_interrupted_replies():
    history = [
        {"role": "user", "content": "Tell me a story", "interrupted": False},
        {"role": "assistant", "content": "Once upon a time.", "interrupted": True},
        {"role": "user", "content": "Stop", "interrupted": False},
    ]
    system, user = summary_request("Summarise.", "", history)
    assert system == {"role": "system", "content": "Summarise."}
    assert user["content"] == (
        "Summary so far:\n(nothing yet)\n\nNext part of the conversation:\n"
        "User: Tell me a story\nAssistant (interrupted): Once upon a time.\nUser: Stop"
    )
    assert "Summary so far:\nEarlier." in summary_request("p", "Earlier.", history)[1]["content"]


def test_clean_summary_drops_inline_reasoning():
    assert clean_summary("<think>hmm\nok</think>\n The summary. ") == "The summary."
    assert clean_summary("<think>only thinking</think>") == ""


def test_live_prefix_matches_raw_whitespace_and_skips_unstored_messages():
    folded = [
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "Hi. How are you?"},
    ]
    live = [
        {"role": "user", "content": "Hello  there "},
        {"role": "developer", "content": "The user interrupted; respond."},
        {"role": "assistant", "content": "Hi.  How are you?"},
        {"role": "user", "content": "Fine"},
    ]
    assert live_prefix(live, folded) == 3
    assert live_prefix(live, folded[:1]) == 1
    assert live_prefix(live[:1], folded) is None
    assert live_prefix(live[2:], folded) is None
    # Compared with the text the context held, where it was kept: the model wrote no
    # space after the quote mark that the spoken sentences put there.
    stored = {"role": "assistant", "content": 'He said. "Go!"', "context_text": 'He said."Go!"'}
    assert live_prefix([{"role": "assistant", "content": 'He said."Go!"'}], [stored]) == 1


def test_apply_fold_keeps_messages_added_since():
    a, b, c, d = ({"role": "user", "content": x} for x in "abcd")
    context = LLMContext(messages=[a, b, c])
    frame = SummaryFoldFrame(context=context, folded=context.messages[:2], summary="S", upto=2)
    context.add_message(d)  # a turn finished while the summary was written
    assert apply_fold(frame)
    assert context.messages == [c, d]
    # A context that no longer starts with the folded messages is left alone.
    assert not apply_fold(frame)
    assert context.messages == [c, d]


# -- folding against a store --


class FakeLLM:
    """Applies fold frames at once, like the LLM service between two requests."""

    def __init__(self) -> None:
        self.summaries: list[str] = []

    async def queue_frame(self, frame) -> None:
        frame.applied = apply_fold(frame)
        if frame.applied:
            self.summaries.append(frame.summary)
        frame.done.set()


class Summariser:
    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, list[tuple[str, str, bool]]]] = []

    async def __call__(self, previous: str, messages: list[dict]) -> str:
        self.calls.append(
            (previous, [(m["role"], m["content"], m["interrupted"]) for m in messages])
        )
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


async def add(store: Storage, sid: int, role: str, text: str, interrupted: bool = False) -> dict:
    model = "m" if role == "assistant" else None
    return await store.add_message(sid, role, text, model=model, interrupted=interrupted)


async def setup_memory(store, summarise, budget, exchanges=2, told=None):
    session = await store.create_session("m", "v", "p")
    sid = session["id"]
    for i in range(exchanges):
        await add(store, sid, "user", f"question {i}")
        await add(store, sid, "assistant", f"answer {i}.")
    session = await store.get_session(sid)
    context = LLMContext(messages=build_context(session, await store.messages(sid)))
    llm = FakeLLM()
    memory = CallMemory(
        store,
        session,
        context,
        llm,
        summarise,
        lambda: budget,
        notify=None if told is None else told.append,
    )
    return memory, context, llm


async def test_under_budget_does_not_summarise(store):
    summarise = Summariser()
    # 38 characters and 15 for each message
    memory, context, llm = await setup_memory(store, summarise, budget=98)
    assert not await memory.fold()
    assert summarise.calls == []


async def test_fold_stores_summary_and_trims_the_context(store):
    summarise = Summariser("Asked two things.")
    memory, context, llm = await setup_memory(store, summarise, budget=97)
    assert await memory.fold()
    stored = await store.messages(memory.session_id)
    session = await store.get_session(memory.session_id)
    assert (session["summary"], session["summary_upto"]) == ("Asked two things.", stored[1]["id"])
    assert summarise.calls == [
        ("", [("user", "question 0", False), ("assistant", "answer 0.", False)])
    ]
    assert [m["content"] for m in context.messages] == ["question 1", "answer 1."]
    assert llm.summaries == ["Asked two things."]
    assert len(stored) == 4  # the folded messages stay in the database
    # The context of the next call is the same as the trimmed one.
    assert build_context(session, stored) == context.messages


async def test_repeated_folds_accumulate_into_one_summary(store):
    summarise = Summariser("S1", "S2")
    memory, context, llm = await setup_memory(store, summarise, budget=97)
    assert await memory.fold()
    sid = memory.session_id
    await add(store, sid, "user", "question 2")
    context.add_message({"role": "user", "content": "question 2"})
    assert not await memory.fold()  # 29 characters, 74 with each message's: within budget
    await add(store, sid, "assistant", "answer 2.")
    context.add_message({"role": "assistant", "content": "answer 2."})
    assert await memory.fold()
    stored = await store.messages(sid)
    session = await store.get_session(sid)
    assert summarise.calls[1][0] == "S1"  # the previous summary goes into the next one
    assert session["summary"] == "S2"
    assert session["summary_upto"] == stored[3]["id"]
    assert [m["content"] for m in context.messages] == ["question 2", "answer 2."]


@pytest.mark.parametrize(
    "failure", [UpstreamError("Ollama is down"), TimeoutError(), "", "<think>…</think>"]
)
async def test_summariser_failure_leaves_everything_as_it_was(store, failure):
    summarise = Summariser(failure, "Recovered.")
    memory, context, llm = await setup_memory(store, summarise, budget=97)
    before = list(context.messages)
    assert not await memory.fold()
    session = await store.get_session(memory.session_id)
    assert (session["summary"], session["summary_upto"]) == ("", None)
    assert context.messages == before
    assert llm.summaries == []
    # The next try (after a later turn) succeeds.
    assert await memory.fold()
    assert (await store.get_session(memory.session_id))["summary"] == "Recovered."


async def test_interrupted_and_adjacent_messages_are_folded_as_stored(store):
    summarise = Summariser("S")
    session = await store.create_session("m", "v", "p")
    sid = session["id"]
    await add(store, sid, "user", "Tell me a long story")
    await add(store, sid, "assistant", "Once upon a time.", interrupted=True)
    await add(store, sid, "user", "Stop")
    await add(store, sid, "user", "Actually, go on")  # the reply to "Stop" was never spoken
    await add(store, sid, "assistant", "The end.")
    session = await store.get_session(sid)
    context = LLMContext(messages=build_context(session, await store.messages(sid)))
    memory = CallMemory(store, session, context, FakeLLM(), summarise, lambda: 40)
    assert await memory.fold()
    assert summarise.calls[0][1] == [
        ("user", "Tell me a long story", False),
        ("assistant", "Once upon a time.", True),
    ]
    assert [m["content"] for m in context.messages] == ["Stop", "Actually, go on", "The end."]


async def test_only_one_fold_runs_at_a_time(store):
    release = asyncio.Event()

    async def summarise(previous, messages):
        calls.append(previous)
        await release.wait()
        return "S"

    calls: list[str] = []
    memory, context, llm = await setup_memory(store, summarise, budget=97)
    memory.request_fold()
    await asyncio.sleep(0.05)
    memory.request_fold()  # a turn ends while the first fold is still running
    await asyncio.sleep(0.05)
    release.set()
    await memory.wait()
    assert calls == [""]
    await memory.close()


async def test_closing_cancels_a_running_fold(store):
    async def summarise(previous, messages):
        await asyncio.Event().wait()

    memory, context, llm = await setup_memory(store, summarise, budget=97)
    memory.request_fold()
    await asyncio.sleep(0.05)
    await memory.close()
    assert (await store.get_session(memory.session_id))["summary"] == ""


async def test_summariser_asks_the_call_s_current_model_server_context_size_and_keep_alive():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((request.url.host, body["model"], body["options"], body["keep_alive"]))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "S"}})

    servers = {"gpu.test": "http://gpu.test", "cpu.test": "http://cpu.test"}
    current = {"model": "big:70b", "server": "gpu.test", "size": 8192, "keep": 7200}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        upstreams = Upstreams(servers, {"tts.test": "http://tts.test"}, client)
        summarise = ollama_summariser(
            upstreams,
            lambda: current["model"],
            "Summarise.",
            5,
            lambda: current["server"],
            lambda: current["size"],
            lambda: current["keep"],
        )
        await summarise("", msgs(("u", 3)))
        # changed mid-call
        current.update(model="small:1b", server="cpu.test", size=4096, keep=-1)
        await summarise("S", msgs(("u", 3)))
    assert seen == [
        ("gpu.test", "big:70b", {"num_ctx": 8192}, 7200),
        ("cpu.test", "small:1b", {"num_ctx": 4096}, -1),
    ]


# -- what the page is told --


def states(told: list[dict]) -> list[str]:
    assert {m["type"] for m in told} <= {"compaction"}
    return [m["state"] for m in told]


async def test_a_fold_tells_the_page_it_started_ended_and_was_switched_in(store):
    told: list[dict] = []

    async def summarise(previous, messages):
        # The page hears of the fold before the summary request goes out.
        assert states(told) == ["started"]
        return "Asked two things."

    memory, context, llm = await setup_memory(store, summarise, budget=97, told=told)
    assert await memory.fold()
    stored = await store.messages(memory.session_id)
    assert told == [
        {"type": "compaction", "state": "started"},
        {
            "type": "compaction",
            "state": "done",
            "summary": "Asked two things.",
            "summary_upto": stored[1]["id"],
            "folded": 2,
            "kept": 2,
        },
        {"type": "compaction", "state": "switched"},
    ]


async def test_no_message_when_no_fold_is_due(store):
    told: list[dict] = []
    memory, context, llm = await setup_memory(store, Summariser(), budget=98, told=told)
    assert not await memory.fold()
    assert told == []


async def test_a_failed_summary_tells_the_page_and_the_retry_starts_over(store):
    told: list[dict] = []
    summarise = Summariser(UpstreamError("Ollama is down"), "Recovered.")
    memory, context, llm = await setup_memory(store, summarise, budget=97, told=told)
    assert not await memory.fold()
    assert states(told) == ["started", "failed"]
    assert await memory.fold()
    assert states(told) == ["started", "failed", "started", "done", "switched"]


async def test_a_refused_switch_is_not_reported_as_switched(store):
    told: list[dict] = []

    async def summarise(previous, messages):
        context.set_messages(context.messages[1:])  # the context changed under the fold
        return "S"

    memory, context, llm = await setup_memory(store, summarise, budget=97, told=told)
    assert not await memory.fold()  # stored, but the call did not switch
    assert llm.summaries == []
    # Stored, so the page shows the new summary; the call itself did not switch.
    assert states(told) == ["started", "done"]


async def test_a_fold_cancelled_with_the_call_sends_nothing_more(store):
    told: list[dict] = []

    async def summarise(previous, messages):
        await asyncio.Event().wait()

    memory, context, llm = await setup_memory(store, summarise, budget=97, told=told)
    memory.request_fold()
    await asyncio.sleep(0.05)
    await memory.close()
    assert states(told) == ["started"]


# -- how many messages stay --


def test_keep_cut_keeps_the_newest_messages_starting_with_the_user():
    history = msgs(*[("u", 10), ("a", 10)] * 4)
    assert keep_cut(history, 2) == 6
    assert keep_cut(history, 4) == 4
    # Three would start with a reply: one more stays.
    assert keep_cut(history, 3) == 4
    assert keep_cut(history, 8) == 0
    assert keep_cut(history, 20) == 0


def test_keeping_none_folds_up_to_the_last_reply():
    history = msgs(("u", 10), ("a", 10), ("u", 10), ("a", 10))
    assert keep_cut(history, 0) == 4
    # A question whose reply may be under way stays.
    assert keep_cut(history + msgs(("u", 10))[:1], 0) == 4


def test_keep_cut_may_start_with_a_reply_when_nothing_else_fits():
    history = msgs(("u", 10), ("a", 10), ("a", 10), ("a", 10))
    assert keep_cut(history, 2) == 2


def test_fold_plan_with_a_number_folds_all_but_those_when_over_budget():
    history = msgs(*[("u", 10), ("a", 10)] * 4)  # 80 characters
    assert fold_plan(history, 80, keep=2) == 0
    assert fold_plan(history, 79, keep=2) == 6
    assert fold_plan(history, 79, keep=0) == 8
    # Asked for now: whatever the budget.
    assert fold_plan(history, 1000, keep=2, now=True) == 6
    assert fold_plan(history, 1000, keep=8, now=True) == 0


def test_fold_plan_automatic_is_the_older_half():
    history = msgs(*[("u", 10), ("a", 10)] * 4)
    assert fold_plan(history, 79) == fold_count(history, 79) == 4
    assert fold_plan(history, 80) == 0
    assert fold_plan(history, 1000, now=True) == 4
    assert fold_plan(msgs(("u", 10)), 1000, now=True) == 0


def test_fold_plan_folds_more_when_the_kept_messages_alone_are_over_budget():
    history = msgs(("u", 10), ("a", 10), ("u", 10), ("a", 10), ("u", 50), ("a", 50))
    # The last four are 120 characters, over a budget of 100: the older half goes,
    # which here keeps the last two.
    assert fold_plan(history, 100, keep=4) == 4
    # The last two alone are 100: they stay as asked.
    assert fold_plan(history, 100, keep=2, now=True) == 4
    assert fold_plan(history, 130, keep=4) == 2


def test_fold_within_folds_only_what_fits_next_to_the_instruction():
    history = msgs(*[("u", 10), ("a", 10)] * 4)
    assert fold_within(history, 6, 60) == 6
    assert fold_within(history, 6, 59) == 4  # the next ones start with the user
    assert fold_within(history, 6, 15) == 1
    assert fold_within(history, 6, 5) == 1  # at least one
    assert fold_within(history, 6, 100, overhead=15) == 4


# -- the settings --


def test_compaction_settings_of_a_session_and_their_changes():
    settings = Compaction.of({"summary": ""})
    assert (settings.how, settings.keep, settings.prompt) == ("separate", -1, None)
    assert not settings.in_chat
    assert settings.instruction == DEFAULT_COMPACTION_PROMPT
    settings.update({"compaction": "chat", "compaction_prompt": "Sum up.", "voice": "v"})
    assert settings.in_chat and settings.keep == -1 and settings.instruction == "Sum up."
    settings.update({"compaction_keep": 4, "compaction_prompt": None})
    assert settings.keep == 4 and settings.instruction == DEFAULT_COMPACTION_PROMPT


def test_the_instruction_in_the_chat_is_stored_only_when_it_is_the_session_s_own():
    assert stored_compaction_prompt(None) is None
    assert stored_compaction_prompt("  ") is None
    assert stored_compaction_prompt(f" {DEFAULT_COMPACTION_PROMPT}\n") is None
    assert stored_compaction_prompt("Sum up.") == "Sum up."
    assert effective_compaction_prompt(None) == DEFAULT_COMPACTION_PROMPT
    assert effective_compaction_prompt(" Sum up. ") == "Sum up."


def test_reasons_for_nothing_to_compact_are_plain():
    assert too_little(0, -1) == (
        "There is nothing to compact: all messages are in the summary already."
    )
    assert too_little(1, -1) == "There is too little to compact: only 1 message after the summary."
    assert too_little(3, 4) == (
        "There is too little to compact: only 3 messages after the summary, and the newest "
        "4 stay word for word."
    )


def test_failures_are_told_in_plain_words():
    assert "Cannot reach" in failure_reason(
        UpstreamError("down", "unreachable"), "the language model server (Ollama)"
    )
    assert failure_reason(TimeoutError()) == "The model took too long to write the summary."
    assert failure_reason(EmptySummary()) == "The model wrote no summary."


# -- a summary in the chat --


class ChatSummariser:
    """Records what a summary in the chat is asked with: the live messages (role and
    content as they are) and the instruction."""

    def __init__(self, *results) -> None:
        self.results = list(results)
        self.calls: list[tuple[list[tuple[str, str]], str]] = []

    async def __call__(self, live: list, instruction: str) -> str:
        self.calls.append(([(m["role"], m["content"]) for m in live], instruction))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


async def test_a_fold_in_the_chat_asks_with_the_live_messages_up_to_the_cut(store):
    in_chat = ChatSummariser("<think>Let me see.</think>They asked twice.")
    memory, context, llm = await setup_memory(store, Summariser(), budget=97)
    # The live context keeps a reply as the model wrote it.
    context.messages[1]["content"] = "answer  0.\n"
    memory.in_chat = in_chat
    memory.compaction = lambda: Compaction("chat", prompt="Sum up.")
    assert await memory.fold()
    assert in_chat.calls == [([("user", "question 0"), ("assistant", "answer  0.\n")], "Sum up.")]
    session = await store.get_session(memory.session_id)
    assert session["summary"] == "They asked twice."  # the reasoning is not kept
    assert llm.summaries == ["They asked twice."]
    assert [m["content"] for m in context.messages] == ["question 1", "answer 1."]


async def test_the_way_of_compacting_is_asked_at_each_fold(store):
    in_chat = ChatSummariser("S2")
    summarise = Summariser("S1")
    memory, context, llm = await setup_memory(store, summarise, budget=1000, exchanges=4)
    settings = Compaction()
    memory.in_chat = in_chat
    memory.compaction = lambda: settings
    assert await memory.fold(now=True)
    assert len(summarise.calls[0][1]) == 4 and in_chat.calls == []
    settings.update({"compaction": "chat", "compaction_keep": 0, "compaction_prompt": "Sum up."})
    await add(store, memory.session_id, "user", "question 4")
    context.add_message({"role": "user", "content": "question 4"})
    await add(store, memory.session_id, "assistant", "answer 4.")
    context.add_message({"role": "assistant", "content": "answer 4."})
    assert await memory.fold(now=True)
    # Keeping none: everything up to the last reply went.
    assert len(in_chat.calls[0][0]) == 6
    assert context.messages == []


async def test_a_fold_in_the_chat_leaves_room_for_its_instruction(store):
    in_chat = ChatSummariser("S1", "S2")
    memory, context, llm = await setup_memory(store, Summariser(), budget=97, exchanges=3)
    memory.in_chat = in_chat
    # 30 characters of instruction leave 52 of the 97 for the folded messages, 15 a
    # message on top of their text: two fit, and the next fold takes the rest.
    memory.compaction = lambda: Compaction("chat", keep=0, prompt="x" * 30)
    memory.request_fold()
    await memory.wait()
    assert [len(live) for live, _ in in_chat.calls] == [2, 2]
    assert [m["content"] for m in context.messages] == ["question 2", "answer 2."]


async def test_a_fold_goes_on_while_the_messages_are_over_budget(store):
    summarise = Summariser("S1", "S2")
    memory, context, llm = await setup_memory(store, summarise, budget=60, exchanges=4)
    memory.request_fold()
    await memory.wait()
    # 8 messages of about 10 characters, 25 each with the overhead: the older half
    # leaves 100, still over 60, so the half of that goes too.
    assert len(summarise.calls) == 2
    assert [m["content"] for m in context.messages] == ["question 3", "answer 3."]


# -- compacting when asked --


async def test_compact_now_folds_under_budget_and_says_it_started(store):
    told: list[dict] = []
    summarise = Summariser("S")
    memory, context, llm = await setup_memory(store, summarise, budget=1000, told=told)
    assert await memory.compact_now() is None
    await memory.wait()
    assert states(told) == ["started", "done", "switched"]
    assert told[1]["folded"] == 2 and told[1]["kept"] == 2
    assert [m["content"] for m in context.messages] == ["question 1", "answer 1."]


async def test_compact_now_with_too_little_says_why_and_tells_the_page_nothing(store):
    told: list[dict] = []
    memory, context, llm = await setup_memory(store, Summariser(), budget=1000, told=told)
    memory.compaction = lambda: Compaction(keep=4)
    assert await memory.compact_now() == too_little(4, 4)
    memory.compaction = lambda: Compaction(keep=2)
    context.messages[0] = {"role": "user", "content": "something else"}
    assert "does not match" in await memory.compact_now()
    assert told == []


async def test_compact_now_while_a_fold_runs_says_so(store):
    release = asyncio.Event()

    async def summarise(previous, messages):
        await release.wait()
        return "S"

    memory, context, llm = await setup_memory(store, summarise, budget=97)
    memory.request_fold()
    await asyncio.sleep(0.05)
    assert await memory.compact_now() == ALREADY_RUNNING
    release.set()
    await memory.wait()
    await memory.close()


async def test_a_failed_compaction_tells_the_page_why(store):
    told: list[dict] = []
    summarise = Summariser(UpstreamError("down", "unreachable"))
    memory, context, llm = await setup_memory(store, summarise, budget=1000, told=told)
    assert await memory.compact_now() is None
    await memory.wait()
    assert told[-1] == {
        "type": "compaction",
        "state": "failed",
        "message": "Cannot reach the language model server (Ollama).",
    }


# -- the request in the chat --


def chat_reply(seen: list[dict], content: str = "S"):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}})

    return handler


async def test_the_request_in_the_chat_is_the_reply_request_with_the_instruction():
    seen: list[dict] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(chat_reply(seen))) as client:
        upstreams = Upstreams(
            {"gpu.test": "http://gpu.test"}, {"tts.test": "http://tts.test"}, client
        )
        llm = MemoryLLMService(
            summary="They like tea.",
            upstreams=upstreams,
            server="gpu.test",
            settings=MemoryLLMService.Settings(
                model="m:7b",
                system_instruction="Be brief.",
                context_size=8192,
                keep_alive=1800,
                reasoning="off",
            ),
        )
        live = [{"role": "user", "content": "Hi "}, {"role": "assistant", "content": "Hello!\n"}]
        reply = await llm.chat_request(live)
        assert await chat_summariser(llm, 5)(live, "Sum up.") == "S"
    (body,) = seen
    assert body["messages"] == [*reply, {"role": "user", "content": "Sum up."}]
    assert reply[0] == {
        "role": "system",
        "content": f"Be brief.\n\n{SUMMARY_HEADER}\nThey like tea.",
    }
    assert reply[1:] == live
    # As a reply asks: the same model, size, keep-alive and reasoning.
    assert (body["model"], body["options"], body["keep_alive"]) == ("m:7b", {"num_ctx": 8192}, 1800)
    assert body["think"] is False


@pytest.mark.parametrize(("reasoning", "think"), [("on", True), ("default", None)])
async def test_the_request_in_the_chat_asks_for_reasoning_as_the_replies_do(reasoning, think):
    seen: list[dict] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(chat_reply(seen))) as client:
        upstreams = Upstreams(
            {"gpu.test": "http://gpu.test"}, {"tts.test": "http://tts.test"}, client
        )
        llm = MemoryLLMService(
            upstreams=upstreams,
            settings=MemoryLLMService.Settings(model="m", reasoning=reasoning),
        )
        await chat_summariser(llm, 5)([], "Sum up.")
    assert seen[0].get("think") == think


# -- compacting without a call --


async def session_with(store, exchanges: int = 2, **settings) -> dict:
    session = await store.create_session("m", "v", "Be brief.", **settings)
    for i in range(exchanges):
        await add(store, session["id"], "user", f"question {i}")
        await add(store, session["id"], "assistant", f"answer {i}.")
    return await store.get_session(session["id"])


def test_a_session_s_instruction_is_the_one_a_call_starts_with():
    upstreams = Upstreams(
        {"ollama.test": "http://ollama.test"}, {"tts.test": "http://tts.test"}, None
    )
    session = {
        "system_prompt": "Be brief.",
        "sound_tags": True,
        "sound_tag_prompt": "Use tags.",
        "summary": "They like tea.",
    }
    llm = MemoryLLMService(
        summary=session["summary"],
        upstreams=upstreams,
        settings=MemoryLLMService.Settings(model="m", system_instruction="Be brief.\n\nUse tags."),
    )
    assert session_instruction(session) == llm.settings.system_instruction
    assert session_instruction({**session, "system_prompt": "", "sound_tags": False}) == (
        f"{SUMMARY_HEADER}\nThey like tea."
    )


async def test_compacting_a_session_without_a_call_in_the_chat(store):
    session = await session_with(store, compaction="chat", context_size=8192, reasoning="off")
    seen: list[dict] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(chat_reply(seen, "New."))) as client:
        upstreams = Upstreams(
            {"gpu.test": "http://gpu.test"}, {"tts.test": "http://tts.test"}, client
        )
        in_chat = session_chat_summariser(
            upstreams, session, "gpu.test", ThinkOption(), 5, context_size=session["context_size"]
        )
        result = await compact_session(store, session, Summariser(), in_chat, 1000, asyncio.Event())
    stored = await store.messages(session["id"])
    assert result == {"summary": "New.", "summary_upto": stored[1]["id"], "folded": 2, "kept": 2}
    assert (await store.get_session(session["id"]))["summary"] == "New."
    (body,) = seen
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "question 0"},
        {"role": "assistant", "content": "answer 0."},
        {"role": "user", "content": DEFAULT_COMPACTION_PROMPT},
    ]
    assert (body["options"], body["think"]) == ({"num_ctx": 8192}, False)


async def test_compacting_a_session_without_a_call_separately(store):
    session = await session_with(store, compaction_keep=0)
    summarise = Summariser("All of it.")
    result = await compact_session(
        store, session, summarise, ChatSummariser(), 1000, asyncio.Event()
    )
    assert (result["folded"], result["kept"]) == (4, 0)
    assert len(summarise.calls[0][1]) == 4


@pytest.mark.parametrize(
    ("exchanges", "failure", "message", "failed"),
    [
        (1, None, "There is too little to compact: only 2 messages after the summary.", False),
        (2, UpstreamError("down", "unreachable"), "Cannot reach the language model server", True),
        (2, "", "The model wrote no summary.", True),
    ],
)
async def test_compacting_without_a_call_that_does_not_happen_stores_nothing(
    store, exchanges, failure, message, failed
):
    session = await session_with(store, exchanges)
    with pytest.raises(NotCompacted) as raised:
        await compact_session(store, session, Summariser(failure), None, 1000, asyncio.Event())
    assert raised.value.message.startswith(message)
    assert raised.value.failed == failed
    assert (await store.get_session(session["id"]))["summary"] == ""


async def test_a_call_stops_a_compaction_without_a_call(store):
    session = await session_with(store)
    stop = asyncio.Event()

    async def summarise(previous, messages):
        await asyncio.Event().wait()

    task = asyncio.create_task(compact_session(store, session, summarise, None, 1000, stop))
    await asyncio.sleep(0.05)
    stop.set()
    with pytest.raises(NotCompacted, match="a call started"):
        await task
    assert (await store.get_session(session["id"]))["summary"] == ""
