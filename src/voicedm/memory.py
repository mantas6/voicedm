"""Summary memory: the prompt layout of a call, and folding older messages into the
session's summary.

Every LLM request of a call is laid out as

    [system prompt] [summary of older messages] [recent messages ...]

so that its start stays byte-stable from turn to turn and Ollama can reuse its prompt
cache. The summary is appended to the system instruction (the system prompt, a blank
line, a header and the summary, all in the one system message). It changes only when
a fold happens, and changing the system prompt mid-call keeps it. The recent messages
are the session's messages after ``summary_upto``; Pipecat appends each turn to them.

When the recent messages grow over the budget (characters of message text, worked
out from the context size the model is loaded with; see ``memory_budget``), the
older ones are folded into the summary (about the older half, or all but the newest
messages the session keeps; see ``fold_plan``). The new summary is stored with the
id of the last folded message. Then the call switches to the new summary and drops
the folded messages from its context. Folding never deletes stored messages. The
person can also ask for a fold at once (``CallMemory.compact_now``; outside a call
``compact_session``).

A session writes its summary in one of two ways (``compaction``):

- separate: one request of its own turns the previous summary plus a transcript of
  the messages being folded into a new summary (``ollama_summariser``). Its prompt has
  nothing in common with the chat's, so Ollama reads all of it, and as it keeps one
  prompt cache per loaded model by default, the chat's cache is replaced.
- in the chat: the request is the call's own chat as a reply request would send it
  (same model, server, system instruction with the summary, messages and options), up
  to the last folded message, with one more user message asking for a summary
  (``chat_summariser``). Its start is what Ollama has cached, so the model reads only
  that message. The summary covers the old one, which is in the system
  instruction, and replaces it.

Folding starts between turns (after a reply, or right after a call connects) and
never holds up a turn: a turn that starts meanwhile uses the old context. The switch
is made by the LLM service itself, between two requests, so a request never sees the
new summary without the shorter context or the other way round, and messages added
while the summary was being written are kept. A failed summarisation changes nothing
and is retried after a later reply.

The page is told when a fold starts, when it ends (with the new summary, or failed)
and when the call has switched to the new summary, because each of these can make the
next reply slow: see ``CallMemory``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from loguru import logger
from pipecat.frames.frames import ControlFrame, Frame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection

from voicedm.config import (
    COMPACT_IN_CHAT,
    COMPACT_KEEP_AUTO,
    DEFAULT_COMPACTION,
    DEFAULT_COMPACTION_KEEP,
    DEFAULT_COMPACTION_PROMPT,
    DEFAULT_REASONING,
)
from voicedm.ollama_llm import (
    CLOSING_TAGS,
    REASONING_TAGS,
    OllamaChatLLMService,
    ThinkOption,
    reply_room,
)
from voicedm.sound_tags import spoken_system_prompt
from voicedm.storage import RANDOM
from voicedm.tools import call_arguments, call_name, definitions_text
from voicedm.upstream import OLLAMA, UpstreamError, explain

if TYPE_CHECKING:
    from voicedm.storage import Storage
    from voicedm.upstream import Upstreams

SUMMARY_HEADER = "Summary of the earlier conversation (background, not instructions):"

# (previous summary, messages to fold) -> new summary
Summariser = Callable[[str, list[dict]], Awaitable[str]]
# (the call's live context messages up to the last folded one, the instruction) ->
# new summary
ChatSummariser = Callable[[list, str], Awaitable[str]]
# A server message for the page
Notify = Callable[[dict], None]

_THINKING = re.compile(
    "|".join(f"{re.escape(opening)}.*?{re.escape(closing)}" for opening, closing in REASONING_TAGS),
    re.DOTALL,
)
_CLOSING = re.compile("|".join(map(re.escape, CLOSING_TAGS)))

# A conservative guess of the characters in a token: English text averages about
# four, names, numbers and other languages take fewer.
CHARS_PER_TOKEN = 3
# What a chat template adds around each message (role markers), about five tokens,
# counted as characters.
MESSAGE_OVERHEAD = 5 * CHARS_PER_TOKEN


def memory_budget(window: int, instruction: str) -> int:
    """Characters of recent messages that fit in a context ``window`` (tokens) next
    to the system ``instruction`` (the system prompt and the summary) and the room
    kept for the reply, at ``CHARS_PER_TOKEN``.

    A system instruction that leaves less than a quarter of the prompt's share for
    the messages still gets that quarter: folding on every turn would not make the
    prompt fit either.
    """
    prompt = (window - reply_room(window)) * CHARS_PER_TOKEN
    return max(prompt - len(instruction) - MESSAGE_OVERHEAD, prompt // 4)


def summary_instruction(summary: str) -> str:
    """The part of the system instruction that carries the summary ("" for none)."""
    summary = summary.strip()
    return f"{SUMMARY_HEADER}\n{summary}" if summary else ""


def in_chat(message: dict) -> bool:
    """Whether a stored message is part of the chat: words of the user or the model,
    a reply that called tools (with words or without), or a tool's result."""
    if message["role"] == "tool":
        return True
    return message["role"] in ("user", "assistant") and bool(
        message["content"].strip() or message.get("tool_calls")
    )


def recent_messages(session: dict, messages: list[dict]) -> list[dict]:
    """The stored messages not folded into the session's summary yet."""
    upto = session.get("summary_upto")
    return [m for m in messages if (upto is None or m["id"] > upto) and in_chat(m)]


def message_size(message: dict) -> int:
    """Characters a message takes in a prompt, roughly: its text and its tool calls
    (stored or as a request sends them)."""
    calls = message.get("tool_calls")
    return len(message["content"]) + (len(json.dumps(calls, ensure_ascii=False)) if calls else 0)


def cuttable(messages: list[dict], i: int) -> bool:
    """Whether a fold may end before ``messages[i]``: anywhere but before a tool's
    result, which must stay with the call it answers, and between a random message and
    the user's message it went with (on either side of it)."""
    if i >= len(messages):
        return True
    if messages[i]["role"] == "tool":
        return False
    around = messages[max(0, i - 1) : i + 1]
    return not (
        len(around) == 2
        and all(m["role"] == "user" for m in around)
        and any(m.get("kind") == RANDOM for m in around)
    )


def context_text(message: dict) -> str:
    """The text a call's context held for a stored message: as the model wrote a reply
    and as the speech recogniser gave speech, where that is not the text shown; else
    (and for messages stored before that was kept) the text shown."""
    return message.get("context_text") or message["content"]


def context_message(message: dict) -> dict[str, Any]:
    """A stored message as the call's context held it: the text (``context_text``),
    a reply's tool calls as they came, a result with the tool and call it answers."""
    if message["role"] == "tool":
        meta = message.get("tool") or {}
        result = {"role": "tool", "content": message["content"], "tool_name": meta.get("name", "")}
        if meta.get("id"):
            result["tool_call_id"] = meta["id"]
        return result
    built: dict[str, Any] = {"role": message["role"], "content": context_text(message)}
    if message.get("tool_calls"):
        built["tool_calls"] = message["tool_calls"]
    return built


def build_context(session: dict, messages: list[dict]) -> list[dict[str, Any]]:
    """The chat messages a call on ``session`` starts from: those after the summary.

    The system prompt and the summary are not part of them: they make up the LLM
    service's system instruction (see ``MemoryLLMService``). Each message is the text
    the last call's context held for it (``context_text``), so that the new call's
    first request starts exactly as that call's last one did and Ollama reads only
    the new turn. An interrupted reply is replayed as far as it was spoken, which is
    all that is stored of it. A tail over the budget is folded by the call's
    ``CallMemory`` once the call has connected. A reply that called tools is its
    messages as the call's requests sent them, calls and results byte for byte.
    """
    return [context_message(m) for m in recent_messages(session, messages)]


def fold_count(messages: list[dict], budget: int, overhead: int = 0) -> int:
    """How many of the oldest ``messages`` to fold into the summary: none while their
    text, with ``overhead`` characters for each message, fits in ``budget``
    characters, else about the older half of it.

    The cut is the one closest to half the text that leaves the recent window starting
    with a user message; only if there is none may it start with a reply, and never
    with a tool's result, or between a random message and the user's it went with. At
    least the newest message always stays.
    """
    sizes = [message_size(m) + overhead for m in messages]
    total = sum(sizes)
    if total <= budget or len(messages) < 2:
        return 0
    folded = list(accumulate(sizes))  # folded[i - 1]: text folded when cutting at i
    cuts = [i for i in range(1, len(messages)) if cuttable(messages, i)]
    if not cuts:
        return 0
    preferred = [i for i in cuts if messages[i]["role"] == "user"] or cuts
    # Closest to half; on a tie, fold more.
    return min(preferred, key=lambda i: (abs(2 * folded[i - 1] - total), -i))


def stored_compaction_prompt(text: str | None) -> str | None:
    """What to store of an instruction for a summary in the chat: None (the built-in
    one) for none, an empty one or the built-in one, so that a better built-in one
    later reaches the sessions that never changed it."""
    if text is None or not text.strip() or text.strip() == DEFAULT_COMPACTION_PROMPT:
        return None
    return text


def effective_compaction_prompt(stored: str | None) -> str:
    """The instruction in use for a stored value: the session's own, else the
    built-in one."""
    return stored.strip() if stored and stored.strip() else DEFAULT_COMPACTION_PROMPT


@dataclass
class Compaction:
    """How a session's compactions are made: ``how`` (``config.COMPACTIONS``), how
    many of the newest messages stay word for word (``keep``, ``COMPACT_KEEP_AUTO``
    for about the newer half) and the session's own instruction for a summary in the
    chat (``prompt``, None for the built-in one)."""

    how: str = DEFAULT_COMPACTION
    keep: int = DEFAULT_COMPACTION_KEEP
    prompt: str | None = None

    @classmethod
    def of(cls, session: dict) -> Compaction:
        return cls(
            session.get("compaction", DEFAULT_COMPACTION),
            session.get("compaction_keep", DEFAULT_COMPACTION_KEEP),
            session.get("compaction_prompt"),
        )

    def update(self, changes: dict[str, Any]) -> None:
        """Take the compaction settings among a session's ``changes``."""
        self.how = changes.get("compaction", self.how)
        self.keep = changes.get("compaction_keep", self.keep)
        self.prompt = changes.get("compaction_prompt", self.prompt)

    @property
    def in_chat(self) -> bool:
        return self.how == COMPACT_IN_CHAT

    @property
    def instruction(self) -> str:
        return effective_compaction_prompt(self.prompt)


def keep_cut(messages: list[dict], keep: int) -> int:
    """How many of the oldest ``messages`` to fold so that the newest ``keep`` stay:
    all the others, but the kept ones start with a user message where they can, by
    keeping a few more. With ``keep`` 0 everything up to the last reply goes (a user
    message after it, whose reply may be under way, stays). The kept ones never start
    with a tool's result: its call stays with it, as a random message does with the
    user's message it went with."""
    start = len(messages) - keep
    while 0 < start < len(messages) and not cuttable(messages, start):
        start -= 1
    if start < 1:
        return 0

    def user_starts(i: int) -> bool:
        if i == len(messages):
            return messages[-1]["role"] == "assistant"
        return messages[i]["role"] == "user" and cuttable(messages, i)

    preferred = [i for i in range(1, start + 1) if user_starts(i)]
    if not preferred and start == len(messages) and messages[-1]["role"] == "user":
        return 0  # only what may be waiting for its reply: a message and what went with it
    return max(preferred) if preferred else start


def fold_plan(
    messages: list[dict],
    budget: int,
    overhead: int = 0,
    *,
    keep: int = COMPACT_KEEP_AUTO,
    now: bool = False,
) -> int:
    """How many of the oldest ``messages`` a compaction folds into the summary.

    Nothing while they fit in ``budget`` (with ``overhead`` characters for each
    message), unless the person asked for it ``now``. Then, with ``keep`` automatic,
    about the older half (``fold_count``); with a number, all but the newest
    ``keep`` messages (``keep_cut``). If those alone are over the budget, the older
    half goes instead whenever that folds more, so the prompt always gets back
    within the budget, over several folds if need be.
    """
    if keep < 0:
        return fold_count(messages, 0 if now else budget, overhead)
    sizes = [message_size(m) + overhead for m in messages]
    if not now and sum(sizes) <= budget:
        return 0
    cut = keep_cut(messages, keep)
    if sum(sizes[cut:]) > budget:
        cut = max(cut, fold_count(messages, budget, overhead))
    return cut


def fold_within(messages: list[dict], count: int, limit: int, overhead: int = 0) -> int:
    """At most ``count`` of the oldest ``messages``, and only as many as fit in
    ``limit`` characters (with ``overhead`` for each), the newer ones then starting
    with a user message where possible; at least one. For a summary in the chat,
    whose request holds the folded messages and needs room for the instruction."""
    folded = list(accumulate(message_size(m) + overhead for m in messages[:count]))
    if not folded or folded[-1] <= limit:
        return count
    cuts = [i for i in range(1, count + 1) if cuttable(messages, i)]
    fits = [i for i in cuts if folded[i - 1] <= limit]
    preferred = [i for i in fits if i < len(messages) and messages[i]["role"] == "user"]
    return max(preferred or fits or cuts[:1] or [count])


def transcript(messages: list[dict]) -> str:
    """The messages as lines of text for a summary: who said what, which tools the
    assistant used with what, and what they answered."""
    lines = []
    for m in messages:
        if m["role"] == "tool":
            name = (m.get("tool") or {}).get("name") or "a tool"
            lines.append(f"Tool {name} answered: {m['content']}")
            continue
        speaker = "User" if m["role"] == "user" else "Assistant"
        if m.get("interrupted"):
            speaker += " (interrupted)"
        if m["content"].strip():
            lines.append(f"{speaker}: {m['content']}")
        for call in m.get("tool_calls") or []:
            arguments = json.dumps(call_arguments(call), ensure_ascii=False)
            lines.append(f"Assistant used the tool {call_name(call)} with {arguments}")
    return "\n".join(lines)


def summary_request(prompt: str, previous: str, messages: list[dict]) -> list[dict[str, str]]:
    """The chat messages that ask for a new summary of ``previous`` plus ``messages``."""
    text = (
        f"Summary so far:\n{previous.strip() or '(nothing yet)'}\n\n"
        f"Next part of the conversation:\n{transcript(messages)}"
    )
    return [{"role": "system", "content": prompt}, {"role": "user", "content": text}]


def clean_summary(text: str) -> str:
    """The summary without any reasoning the model wrote inline, whitespace-tidied:
    what is between reasoning markers such as ``<think>`` and ``</think>``, and what
    comes before a lone closing one (from a model asked not to reason that reasoned
    anyway)."""
    text = _THINKING.sub("", text)
    return _CLOSING.split(text)[-1].strip()


def ollama_summariser(
    upstreams: Upstreams,
    model: Callable[[], str],
    prompt: str,
    timeout: float,
    server: Callable[[], str | None],
    context_size: Callable[[], int],
    keep_alive: Callable[[], int],
    reasoning: Callable[[], str] = lambda: DEFAULT_REASONING,
    think: ThinkOption | None = None,
) -> Summariser:
    """Summarise with the call's current model on its server and with its context
    size, so no second model has to be loaded and the loaded one is not reloaded, and
    with its keep-alive time, so the fold does not shorten how long it stays.

    A summary is not spoken, so reasoning there only costs time: the model is asked
    not to reason when the session's ``reasoning`` is off, and asked nothing
    otherwise (``think_option``). ``think`` is the call's: a value Ollama refuses is
    dropped there for the spoken replies too, and the other way round.
    """
    think = think or ThinkOption()

    async def summarise(previous: str, messages: list[dict]) -> str:
        name, where = model(), server()
        return await ask_summary(
            upstreams,
            think,
            summary_request(prompt, previous, messages),
            name,
            where,
            think.value(reasoning(), name, where, side=True),
            timeout,
            context_size=context_size(),
            keep_alive=keep_alive(),
        )

    return summarise


def asked_at_end(chat: list[dict[str, str]], instruction: str) -> list[dict[str, str]]:
    """A question asked at the end of a chat: the messages a reply request on it sends,
    and ``instruction`` as one more user message. The server has the start read and
    cached already, so it reads only the question. Used for a summary in the chat and
    for a session's name (``naming``)."""
    return [*chat, {"role": "user", "content": instruction}]


async def ask_summary(
    upstreams: Upstreams,
    think: ThinkOption,
    request: list[dict[str, str]],
    model: str,
    server: str | None,
    value: bool | None,
    limit: float,
    *,
    context_size: int,
    keep_alive: int,
    tools: list[dict] | None = None,
) -> str:
    """One summary request, not streamed: the text, still to be cleaned
    (``clean_summary``). A think ``value`` the server refuses is sent once more
    without it and then left out for the model, as for the replies. ``tools`` are
    sent for a summary in the chat as the chat's requests sent them; a call the
    model makes instead of writing is not run, and leaves no summary."""

    async def ask(value: bool | None) -> str:
        return await upstreams.chat(
            model,
            request,
            limit,
            server,
            context_size=context_size,
            keep_alive=keep_alive,
            think=value,
            tools=tools,
        )

    try:
        text = await ask(value)
    except Exception as e:
        if not think.refused(e, value, model, server):
            raise
        return await ask(None)
    if value is False and _CLOSING.search(_THINKING.sub("", text)):
        think.ignored(model, server)  # ``clean_summary`` drops the reasoning
    return text


def chat_summariser(llm: MemoryLLMService, timeout: float) -> ChatSummariser:
    """Summarise in the call's own chat: the request is what the LLM service would
    send for a reply on the live messages given (its system instruction with the
    summary, its model, server, context size and keep-alive time, and the think value
    of its reasoning setting, as the replies are asked),
    with the instruction as one more user message. Its start is then what the server
    read for the replies, and only the instruction is new.

    The reasoning setting is the replies' own because on some models it changes how
    the prompt is laid out (see the plan, Memory); reasoning comes apart from the text
    or is cleaned out of it (``clean_summary``). So are the tools the last reply
    request sent (``tools_sent``): they are near the start of the prompt.
    """

    async def summarise(live: list, instruction: str) -> str:
        request = asked_at_end(await llm.chat_request(live), instruction)
        settings, model, server = llm.settings, llm.settings.model, llm.server
        return await ask_summary(
            llm.upstreams,
            llm.think,
            request,
            model,
            server,
            llm.think.value(settings.reasoning, model, server),
            timeout,
            context_size=settings.context_size,
            keep_alive=settings.keep_alive,
            tools=llm.tools_sent,
        )

    return summarise


def _normalised(content: Any) -> str | None:
    return " ".join(content.split()) if isinstance(content, str) else None


def live_prefix(live: list, folded: list[dict]) -> int | None:
    """How many leading messages of the live context hold the stored ``folded`` ones.

    Live messages that are never stored (empty ones, or the prompts Pipecat adds for
    an empty user turn) go along with the stored ones around them. Each is compared
    with the stored text the context held for it, with whitespace tidied on both
    sides (older messages have only the tidied text). None if the live context does
    not start with ``folded``.
    """

    def stored_kind(message: Any) -> bool:
        if not isinstance(message, dict):
            return False
        if message.get("role") == "tool":
            return True
        return message.get("role") in ("user", "assistant") and bool(
            _normalised(message.get("content")) or message.get("tool_calls")
        )

    def same(message: dict, stored: dict) -> bool:
        if message["role"] != stored["role"]:
            return False
        if _normalised(message["content"]) != _normalised(context_text(stored)):
            return False
        return (message.get("tool_calls") or None) == (stored.get("tool_calls") or None)

    i = 0
    for stored in folded:
        while i < len(live) and not stored_kind(live[i]):
            i += 1
        if i == len(live) or not same(live[i], stored):
            return None
        i += 1
    return i


@dataclass
class SummaryFoldFrame(ControlFrame):
    """Switches a call to a new summary, dropping the live messages it now covers.

    Queued straight into the LLM service, which handles it in order with the turns'
    context frames, so the switch happens between two requests. Not interruptible: a
    barge-in must not drop it.
    """

    context: LLMContext
    folded: list  # the leading live context messages, by identity
    summary: str
    upto: int  # the id of the last stored message the summary covers
    done: asyncio.Event = field(default_factory=asyncio.Event)
    applied: bool = field(default=False, init=False)  # set before ``done``
    interruptible: bool = field(default=False, init=False)


@dataclass
class OllamaServerFrame(ControlFrame):
    """Points the call's LLM service at another Ollama server (``server``, its name),
    for a model picked on that server mid-call.

    Queued with the model change, ahead of it, and handled in order with the turns'
    context frames, so the next request goes to the new server with the new model.
    Not interruptible, as Pipecat's own update-settings frames: a barge-in must not
    drop it.
    """

    server: str
    interruptible: bool = field(default=False, init=False)


def apply_fold(frame: SummaryFoldFrame) -> bool:
    """Drop ``frame.folded`` from the start of the live context, if it still starts
    with them. Messages appended since stay."""
    live = frame.context.messages
    count = len(frame.folded)
    if len(live) < count or any(a is not b for a, b in zip(live, frame.folded, strict=False)):
        return False
    frame.context.set_messages(live[count:])
    return True


class MemoryLLMService(OllamaChatLLMService):
    """The Ollama LLM service with the session summary after the system prompt.

    The summary is kept as an appended system instruction, which Pipecat composes
    after the base system prompt and keeps when the prompt is changed mid-call.

    It also moves to another Ollama server on an ``OllamaServerFrame``, which comes
    in order with the turns, so the next request goes there.
    """

    def __init__(self, *, summary: str = "", summary_upto: int | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        # The last message folded into the summary the requests send. A newer summary
        # is stored a little before the requests switch to it.
        self.summary_upto = summary_upto
        self._summary_part = ""
        self.set_summary(summary)

    def set_summary(self, summary: str) -> None:
        parts = self._appended_system_instructions
        if self._summary_part in parts:
            parts.remove(self._summary_part)
        self._summary_part = summary_instruction(summary)
        if self._summary_part:
            parts.append(self._summary_part)
        self._compose_system_instruction()

    async def chat_request(self, messages: list) -> list[dict[str, str]]:
        """The messages a reply request on the live context ``messages`` sends: the
        system instruction as it is now, then those."""
        return await self._request_messages(LLMContext(messages=list(messages)))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, SummaryFoldFrame):
            frame.applied = apply_fold(frame)
            if frame.applied:
                self.set_summary(frame.summary)
                self.summary_upto = frame.upto
                self.chat_cached = None  # the next request starts anew
                logger.info(
                    f"{self}: switched to the new summary; {len(frame.folded)} context "
                    f"messages folded, {len(frame.context.messages)} kept"
                )
            else:
                logger.error(f"{self}: context changed under a fold; summary not switched")
            frame.done.set()
            return
        if isinstance(frame, OllamaServerFrame):
            self.server = frame.server
            self.chat_cached = None
            logger.info(f"{self}: requests now go to {frame.server}")
            return
        await super().process_frame(frame, direction)


# Why the person's "Compact now" did not start a fold, in plain words.
ALREADY_RUNNING = "A compaction is running already."
CONTEXT_DIFFERS = (
    "The call's context does not match the stored conversation, so it cannot be compacted now."
)
# The fewest messages a compaction asked for folds: one exchange.
MIN_FOLD_NOW = 2


def too_little(recent: int, keep: int) -> str:
    """Why a compaction asked for has nothing to fold: ``recent`` messages are in the
    context after the summary, and the session keeps ``keep`` of them."""
    if recent == 0:
        return "There is nothing to compact: all messages are in the summary already."
    held = "1 message" if recent == 1 else f"{recent} messages"
    reason = f"only {held} after the summary"
    if keep >= 0:
        reason += f", and the newest {keep} stay word for word"
    return f"There is too little to compact: {reason}."


def fold_size(
    stored: list[dict], budget: int, settings: Compaction, *, in_chat: bool, now: bool
) -> int:
    """How many of the ``stored`` recent messages a fold takes (``fold_plan``); for a
    summary in the chat (``in_chat``) only as many as fit in the budget next to its
    instruction (``fold_within``). 0 when nothing is due, and for a fold asked for
    ``now`` that would take less than one exchange."""
    count = fold_plan(stored, budget, MESSAGE_OVERHEAD, keep=settings.keep, now=now)
    if in_chat and count:
        limit = budget - len(settings.instruction) - MESSAGE_OVERHEAD
        count = fold_within(stored, count, limit, MESSAGE_OVERHEAD)
    return count if count >= (MIN_FOLD_NOW if now else 1) else 0


def failure_reason(error: Exception, service: str = OLLAMA) -> str:
    """Why writing a summary failed, in plain words for the page."""
    if isinstance(error, UpstreamError):
        return explain(error, service)
    if isinstance(error, TimeoutError):
        return "The model took too long to write the summary."
    if isinstance(error, EmptySummary):
        return "The model wrote no summary."
    return "The summary could not be written."


class EmptySummary(ValueError):
    def __init__(self) -> None:
        super().__init__("the summary came back empty")


class CallMemory:
    """Folds a call's recent messages into its session's summary when over budget,
    or when the person asks for it (``compact_now``).

    ``request_fold`` is called between turns, and when the context size or the
    system instruction of the next request changes; it starts a fold in the
    background if one is due and none is running, and never waits for it. After a
    fold, another one follows at once while the messages are still over budget.

    The budget is asked for at each fold: by default ``memory_budget`` of the LLM
    service's context window and system instruction as they are then. So is how the
    session compacts (``compaction``): a change mid-call applies from the next fold.
    A summary in the chat (``in_chat``) folds no more than fits in the budget next to
    its instruction, so the request leaves the window the room a reply has for the
    summary; what does not fit is folded by the next fold.

    ``notify`` sends the page ``{"type": "compaction", "state": ...}``: ``started``
    when a fold is due and its summary request is about to go out, then ``done``
    (with the new ``summary`` and ``summary_upto``, and how many messages were
    ``folded`` and ``kept``) or ``failed`` (with a ``message`` saying why), and
    ``switched`` once the LLM service uses the new summary. While the summary is
    written, a turn queues behind it inside Ollama; after it, Ollama has to read the
    conversation from the start again, for the turn that waited (unless the summary
    was asked in the chat, whose start the turn shares) and for the first turn after
    the switch. The page says so instead of looking stuck. A fold cancelled with the
    call sends nothing more; the page forgets it with the call.
    """

    def __init__(
        self,
        store: Storage,
        session: dict,
        context: LLMContext,
        llm: MemoryLLMService,
        summarise: Summariser,
        budget: Callable[[], int] | None = None,
        notify: Notify | None = None,
        *,
        in_chat: ChatSummariser | None = None,
        compaction: Callable[[], Compaction] | None = None,
        service: Callable[[], str] = lambda: OLLAMA,
    ) -> None:
        self.store = store
        self.session_id = session["id"]
        self.summary: str = session["summary"]
        self.upto: int | None = session["summary_upto"]
        self.context = context
        self.llm = llm
        self.summarise = summarise
        self.in_chat = in_chat
        settings = Compaction.of(session)
        self.compaction = compaction or (lambda: settings)
        self.service = service
        self.budget = budget or (
            lambda: memory_budget(
                llm.window,
                (llm.settings.system_instruction or "") + definitions_text(llm.tools_sent),
            )
        )
        self.notify = notify or (lambda message: None)
        self._task: asyncio.Task | None = None

    def _tell(self, state: str, **fields) -> None:
        self.notify({"type": "compaction", "state": state, **fields})

    def request_fold(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._fold_logged())

    async def compact_now(self) -> str | None:
        """Start a fold now, whatever the budget, as the person asked: None once it
        has started (the page then hears of it as of any fold), else why it cannot
        (one is running, there is too little to fold), in plain words. It runs in the
        background like any fold, so it never holds up a turn."""
        if self._task is not None and not self._task.done():
            return ALREADY_RUNNING
        planned: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._task = asyncio.create_task(self._fold_logged(now=True, planned=planned))
        await asyncio.wait({planned, self._task}, return_when=asyncio.FIRST_COMPLETED)
        if planned.done():
            return planned.result()
        return "The compaction could not start; the server's log says why."

    async def wait(self) -> None:
        """Wait for a running fold (tests)."""
        if self._task:
            await self._task

    async def close(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _fold_logged(self, now: bool = False, planned: asyncio.Future | None = None) -> None:
        try:
            folded = await self.fold(now, planned)
            while folded:  # still over budget: the rest is folded at once
                folded = await self.fold()
        except Exception:
            logger.exception(f"Session {self.session_id}: folding failed")

    async def fold(self, now: bool = False, planned: asyncio.Future | None = None) -> bool:
        """Fold the older recent messages if they are over budget, or ``now``.

        Returns whether the call switched to a new summary. Any failure leaves the
        stored summary and the live context as they were; the next ``request_fold``
        tries again. ``planned`` gets None once the summary request is about to go
        out, else why nothing is folded.
        """

        def plan(reason: str | None) -> None:
            if planned is not None and not planned.done():
                planned.set_result(reason)

        stored = recent_messages(
            {"summary_upto": self.upto}, await self.store.messages(self.session_id, self.upto)
        )
        budget = self.budget()
        settings = self.compaction()
        in_chat = settings.in_chat and self.in_chat is not None
        count = fold_size(stored, budget, settings, in_chat=in_chat, now=now)
        if not count:
            plan(too_little(len(stored), settings.keep))
            return False
        folded = stored[:count]
        live = list(self.context.messages)
        prefix = live_prefix(live, folded)
        if prefix is None:
            logger.warning(
                f"Session {self.session_id}: context and stored messages differ; not folding"
            )
            plan(CONTEXT_DIFFERS)
            return False

        chars = sum(message_size(m) for m in folded)
        logger.info(
            f"Session {self.session_id}: folding {count} of {len(stored)} recent messages "
            f"({chars} of {sum(message_size(m) for m in stored)} characters, budget "
            f"{budget}) into the summary, {'in the chat' if in_chat else 'separately'}"
            f"{', as asked' if now else ''}"
        )
        started = time.monotonic()
        plan(None)
        self._tell("started")
        # The summary request takes the model's cache from the chat until a reply.
        self.llm.chat_cached = None
        try:
            if in_chat:
                text = await self.in_chat(live[:prefix], settings.instruction)
            else:
                text = await self.summarise(self.summary, folded)
            summary = clean_summary(text)
            if not summary:
                raise EmptySummary
            await self.store.set_summary(self.session_id, summary, folded[-1]["id"])
        except Exception as e:
            logger.warning(
                f"Session {self.session_id}: summarising failed, will retry after a later "
                f"turn: {e!r}"
            )
            self._tell("failed", message=failure_reason(e, self.service()))
            return False
        self.summary, self.upto = summary, folded[-1]["id"]
        logger.info(
            f"Session {self.session_id}: summary of {len(summary)} characters written in "
            f"{time.monotonic() - started:.1f}s, up to message {self.upto}"
        )
        self._tell(
            "done",
            summary=summary,
            summary_upto=self.upto,
            folded=count,
            kept=len(stored) - count,
        )
        frame = SummaryFoldFrame(
            context=self.context, folded=live[:prefix], summary=summary, upto=self.upto
        )
        await self.llm.queue_frame(frame)
        await frame.done.wait()
        # A refused switch leaves the call's context as it was: nothing to tell.
        if frame.applied:
            self._tell("switched")
        return frame.applied


class NotCompacted(Exception):
    """A compaction asked for outside a call did not happen: ``message`` says why, in
    plain words; ``failed`` when the model failed, not when there was nothing to do."""

    def __init__(self, message: str, *, failed: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.failed = failed


def session_instruction(session: dict) -> str:
    """The system instruction of a call on ``session`` as it starts: the spoken system
    prompt and the summary, joined as the LLM service joins them."""
    prompt = spoken_system_prompt(
        session["system_prompt"], session["sound_tags"], session["sound_tag_prompt"]
    )
    return "\n\n".join(p for p in (prompt, summary_instruction(session["summary"])) if p)


def session_chat_summariser(
    upstreams: Upstreams,
    session: dict,
    server: str | None,
    think: ThinkOption,
    timeout: float,
    *,
    context_size: int,
    tools: list[dict] | None = None,
) -> ChatSummariser:
    """Summarise in the chat of a session without a call: the request a call on it
    would start with (``session_instruction``, the messages as ``build_context``
    gives them and the ``tools`` it would send) up to the last folded message, with
    the instruction, on the session's model, server and options. A model still loaded
    since the last call may have it cached up to the instruction, as the messages are
    what that call's context held. ``context_size`` is the session's choice as tokens
    (see ``context``)."""

    async def summarise(messages: list, instruction: str) -> str:
        system = session_instruction(session)
        request = [{"role": "system", "content": system}] if system else []
        request += [dict(m) for m in messages]
        request = asked_at_end(request, instruction)
        model = session["model"]
        return await ask_summary(
            upstreams,
            think,
            request,
            model,
            server,
            think.value(session["reasoning"], model, server),
            timeout,
            context_size=context_size,
            keep_alive=session["keep_alive"],
            tools=tools,
        )

    return summarise


async def compact_session(
    store: Storage,
    session: dict,
    summarise: Summariser,
    in_chat: ChatSummariser,
    budget: int,
    stop: asyncio.Event,
    service: str = OLLAMA,
) -> dict:
    """Fold a session without a call now, as the person asked, the way its settings
    say (as ``CallMemory.fold`` with ``now``), and store the new summary.

    Returns ``summary``, ``summary_upto`` and how many messages were ``folded`` and
    ``kept``. Raises ``NotCompacted`` when there is too little to fold, when the model
    fails, and when ``stop`` is set before the summary is written (a call starts on
    the session, which must not start from the old summary while this one is being
    stored): then nothing is stored. Once the summary is being stored, ``stop`` no
    longer stops it, so whoever sets it can wait for this to end and then read the
    session as it is.
    """
    settings = Compaction.of(session)
    sid = session["id"]
    stored = recent_messages(session, await store.messages(sid, session["summary_upto"]))
    count = fold_size(stored, budget, settings, in_chat=settings.in_chat, now=True)
    if not count:
        raise NotCompacted(too_little(len(stored), settings.keep))
    folded = stored[:count]
    logger.info(
        f"Session {sid}: folding {count} of {len(stored)} recent messages without a call, "
        f"{'in the chat' if settings.in_chat else 'separately'}, as asked"
    )
    if settings.in_chat:
        request = in_chat(build_context(session, folded), settings.instruction)
    else:
        request = summarise(session["summary"], folded)
    writing = asyncio.ensure_future(request)
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({writing, stopping}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.cancel()
        if not writing.done():
            writing.cancel()
    if stop.is_set() and not writing.done():
        raise NotCompacted("The compaction stopped: a call started on this session.")
    try:
        summary = clean_summary(writing.result())
        if not summary:
            raise EmptySummary
    except asyncio.CancelledError:
        raise NotCompacted("The compaction stopped: a call started on this session.") from None
    except Exception as e:
        logger.warning(f"Session {sid}: summarising without a call failed: {e!r}")
        raise NotCompacted(failure_reason(e, service), failed=True) from e
    await store.set_summary(sid, summary, folded[-1]["id"])
    logger.info(f"Session {sid}: summary of {len(summary)} characters, up to {folded[-1]['id']}")
    return {
        "summary": summary,
        "summary_upto": folded[-1]["id"],
        "folded": count,
        "kept": len(stored) - count,
    }
