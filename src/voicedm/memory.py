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
older half is folded into the summary: one separate request to Ollama turns the
previous summary plus the messages being folded into a new summary, which is stored
with the id of the last folded message. Then the call switches to the new summary
and drops the folded messages from its context. Folding never deletes stored messages.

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

from voicedm.config import DEFAULT_REASONING
from voicedm.ollama_llm import (
    CLOSING_TAGS,
    REASONING_TAGS,
    OllamaChatLLMService,
    ThinkOption,
    reply_room,
)

if TYPE_CHECKING:
    from voicedm.storage import Storage
    from voicedm.upstream import Upstreams

SUMMARY_HEADER = "Summary of the earlier conversation (background, not instructions):"

# (previous summary, messages to fold) -> new summary
Summariser = Callable[[str, list[dict]], Awaitable[str]]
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


def recent_messages(session: dict, messages: list[dict]) -> list[dict]:
    """The stored messages not folded into the session's summary yet."""
    upto = session.get("summary_upto")
    return [
        m
        for m in messages
        if (upto is None or m["id"] > upto)
        and m["role"] in ("user", "assistant")
        and m["content"].strip()
    ]


def context_text(message: dict) -> str:
    """The text a call's context held for a stored message: as the model wrote a reply
    and as the speech recogniser gave speech, where that is not the text shown; else
    (and for messages stored before that was kept) the text shown."""
    return message.get("context_text") or message["content"]


def build_context(session: dict, messages: list[dict]) -> list[dict[str, str]]:
    """The chat messages a call on ``session`` starts from: those after the summary.

    The system prompt and the summary are not part of them: they make up the LLM
    service's system instruction (see ``MemoryLLMService``). Each message is the text
    the last call's context held for it (``context_text``), so that the new call's
    first request starts exactly as that call's last one did and Ollama reads only
    the new turn. An interrupted reply is replayed as far as it was spoken, which is
    all that is stored of it. A tail over the budget is folded by the call's
    ``CallMemory`` once the call has connected.
    """
    return [
        {"role": m["role"], "content": context_text(m)} for m in recent_messages(session, messages)
    ]


def fold_count(messages: list[dict], budget: int, overhead: int = 0) -> int:
    """How many of the oldest ``messages`` to fold into the summary: none while their
    text, with ``overhead`` characters for each message, fits in ``budget``
    characters, else about the older half of it.

    The cut is the one closest to half the text that leaves the recent window starting
    with a user message; only if there is none may it start with a reply. At least the
    newest message always stays.
    """
    sizes = [len(m["content"]) + overhead for m in messages]
    total = sum(sizes)
    if total <= budget or len(messages) < 2:
        return 0
    folded = list(accumulate(sizes))  # folded[i - 1]: text folded when cutting at i
    cuts = range(1, len(messages))
    preferred = [i for i in cuts if messages[i]["role"] == "user"] or list(cuts)
    # Closest to half; on a tie, fold more.
    return min(preferred, key=lambda i: (abs(2 * folded[i - 1] - total), -i))


def transcript(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        speaker = "User" if m["role"] == "user" else "Assistant"
        if m.get("interrupted"):
            speaker += " (interrupted)"
        lines.append(f"{speaker}: {m['content']}")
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
        request = summary_request(prompt, previous, messages)
        name, where = model(), server()
        value = think.value(reasoning(), name, where, side=True)

        async def ask(value: bool | None) -> str:
            return await upstreams.chat(
                name,
                request,
                timeout,
                where,
                context_size=context_size(),
                keep_alive=keep_alive(),
                think=value,
            )

        try:
            text = await ask(value)
        except Exception as e:
            if not think.refused(e, value, name, where):
                raise
            return await ask(None)
        if value is False and _CLOSING.search(_THINKING.sub("", text)):
            think.ignored(name, where)  # ``clean_summary`` drops the reasoning
        return text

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
        return (
            isinstance(message, dict)
            and message.get("role") in ("user", "assistant")
            and bool(_normalised(message.get("content")))
        )

    i = 0
    for stored in folded:
        while i < len(live) and not stored_kind(live[i]):
            i += 1
        if i == len(live):
            return None
        message = live[i]
        if message["role"] != stored["role"] or _normalised(message["content"]) != _normalised(
            context_text(stored)
        ):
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

    def __init__(self, *, summary: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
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

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, SummaryFoldFrame):
            frame.applied = apply_fold(frame)
            if frame.applied:
                self.set_summary(frame.summary)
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
            logger.info(f"{self}: requests now go to {frame.server}")
            return
        await super().process_frame(frame, direction)


class CallMemory:
    """Folds a call's recent messages into its session's summary when over budget.

    ``request_fold`` is called between turns, and when the context size or the
    system instruction of the next request changes; it starts a fold in the
    background if one is due and none is running, and never waits for it.

    The budget is asked for at each fold: by default ``memory_budget`` of the LLM
    service's context window and system instruction as they are then.

    ``notify`` sends the page ``{"type": "compaction", "state": ...}``: ``started``
    when a fold is due and its summary request is about to go out, then ``done``
    (with the new ``summary`` and ``summary_upto``) or ``failed``, and ``switched``
    once the LLM service uses the new summary. While the summary is written, a turn
    queues behind it inside Ollama; after it, Ollama has to read the conversation from
    the start again, for the turn that waited and for the first turn after the switch.
    The page says so instead of looking stuck. A fold cancelled with the call sends
    nothing more; the page forgets it with the call.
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
    ) -> None:
        self.store = store
        self.session_id = session["id"]
        self.summary: str = session["summary"]
        self.upto: int | None = session["summary_upto"]
        self.context = context
        self.llm = llm
        self.summarise = summarise
        self.budget = budget or (
            lambda: memory_budget(llm.window, llm.settings.system_instruction or "")
        )
        self.notify = notify or (lambda message: None)
        self._task: asyncio.Task | None = None

    def _tell(self, state: str, **fields) -> None:
        self.notify({"type": "compaction", "state": state, **fields})

    def request_fold(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._fold_logged())

    async def wait(self) -> None:
        """Wait for a running fold (tests)."""
        if self._task:
            await self._task

    async def close(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task

    async def _fold_logged(self) -> None:
        try:
            await self.fold()
        except Exception:
            logger.exception(f"Session {self.session_id}: folding failed")

    async def fold(self) -> bool:
        """Fold the older half of the recent messages if they are over budget.

        Returns whether a fold happened. Any failure leaves the stored summary and the
        live context as they were; the next ``request_fold`` tries again.
        """
        stored = recent_messages(
            {"summary_upto": self.upto}, await self.store.messages(self.session_id, self.upto)
        )
        budget = self.budget()
        count = fold_count(stored, budget, MESSAGE_OVERHEAD)
        if not count:
            return False
        folded = stored[:count]
        live = list(self.context.messages)
        prefix = live_prefix(live, folded)
        if prefix is None:
            logger.warning(
                f"Session {self.session_id}: context and stored messages differ; not folding"
            )
            return False

        chars = sum(len(m["content"]) for m in folded)
        logger.info(
            f"Session {self.session_id}: folding {count} of {len(stored)} recent messages "
            f"({chars} of {sum(len(m['content']) for m in stored)} characters, budget "
            f"{budget}) into the summary"
        )
        started = time.monotonic()
        self._tell("started")
        try:
            summary = clean_summary(await self.summarise(self.summary, folded))
            if not summary:
                raise ValueError("the summary came back empty")
            await self.store.set_summary(self.session_id, summary, folded[-1]["id"])
        except Exception as e:
            logger.warning(
                f"Session {self.session_id}: summarising failed, will retry after a later "
                f"turn: {e!r}"
            )
            self._tell("failed")
            return False
        self.summary, self.upto = summary, folded[-1]["id"]
        logger.info(
            f"Session {self.session_id}: summary of {len(summary)} characters written in "
            f"{time.monotonic() - started:.1f}s, up to message {self.upto}"
        )
        self._tell("done", summary=summary, summary_upto=self.upto)
        frame = SummaryFoldFrame(context=self.context, folded=live[:prefix], summary=summary)
        await self.llm.queue_frame(frame)
        await frame.done.wait()
        # A refused switch leaves the call's context as it was: nothing to tell.
        if frame.applied:
            self._tell("switched")
        return True
