"""Naming sessions: after a call, the session's own model gives it a short title.

The title is asked for at the end of the call's own chat. The request is the one a
reply request on the context the call ended with would send (same model, server,
system instruction with the summary, messages and options), with one more user
message at the end that asks for a title (``memory.asked_at_end``, as for a
summary in the chat). Ollama reuses its prompt
cache for the unchanged start of a prompt, so the model reads only that message and
writes a few words; and the next request of the chat (a later call on the session)
shares the start of the title request's prompt, so it is still read from the cache.
Nothing of the exchange is stored as messages or goes into a later call's context.

Everything that would make Ollama read the chat again, or reload the model, is
avoided by not naming then (see ``SessionNamer.name``):

- The request is taken from the call as it ends (``chat_end``): the context as the
  model wrote it, not the stored messages (spoken text with tidied whitespace), and
  only while Ollama's cache is known to hold it: after a reply, and not after a
  summary request, a summary switch or a change of model, server, context size,
  system prompt or reasoning that no reply has followed yet.
- It sends the replies' context size, keep-alive time and ``think`` value: another
  size reloads the model, and for some model families the reasoning setting changes
  the start of the rendered prompt. Reasoning the model writes is dropped from the
  title.
- The model must still be loaded, with the size the call had: else the request would
  load it just for a title.
- The chat, the instruction and the title must fit in the context window: Ollama cuts
  a prompt that does not fit at the front, and would shift the window to write past
  its end; either loses the cache. What the request may write is capped to the room
  left.
- Ollama serves one request at a time by default, so a call that starts (on any
  session), or a compaction asked for without a call, must not wait behind a title:
  ``SessionNamer.cancel`` stops it, and the session is named after a later call.

A session is named once, when it has none and has had at least ``MIN_USER_MESSAGES``
messages from the user and as many replies: a first exchange is often only a
greeting. A name the person typed is never replaced, and neither is one the model gave.
"""

from __future__ import annotations

import asyncio
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from loguru import logger

from voicedm.memory import (
    CHARS_PER_TOKEN,
    MESSAGE_OVERHEAD,
    asked_at_end,
    clean_summary,
    message_size,
)
from voicedm.ollama_llm import REASONING_TAGS
from voicedm.storage import UNSAID_KINDS, auto_title
from voicedm.tools import definitions_text

if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_context import LLMContext

    from voicedm.memory import MemoryLLMService
    from voicedm.storage import Storage
    from voicedm.upstream import Upstreams

# The fewest messages from the user, and replies, a session needs to be named.
MIN_USER_MESSAGES = 2
# Tokens a title takes written out, with room to spare: less room left in the context
# window than this, and the session is not named.
TITLE_TOKENS = 48
# The most a title request may write when the model may reason first.
REASONING_TOKENS = 1024
# Seconds a title request may take.
TITLE_TIMEOUT = 120.0
# An answer with more words than this is no title (the model answered in its role).
TITLE_WORDS = 12

# A label a model puts before the title: "Title:", "**Conversation title** -".
_LABEL = re.compile(r"^(?:[\w ]{0,20}\btitle\b|name)\s*[:\-–—]\s*", re.IGNORECASE)
_MARKUP = "*_`#>~"
_QUOTES = "\"'“”‘’«»„‚「」『』"


def clean_title(text: str) -> str | None:
    """The title in a model's answer, or None if it holds none.

    What models add goes: reasoning written into the text (also reasoning that was
    cut off before it ended), lines after the first one with words, markdown, a
    "Title:" label, quotes around it and a full stop or colon at its end. A long title
    is cut at a word (``auto_title``). An answer longer than ``TITLE_WORDS`` words is
    a reply, not a title."""
    text = clean_summary(text)
    for opening, _ in REASONING_TAGS:
        text = text.split(opening, 1)[0]
    lines = [line for line in text.splitlines() if any(c.isalnum() for c in line)]
    if not lines:
        return None
    title = lines[0].strip()
    previous = None
    while title != previous:
        previous = title
        title = title.strip().lstrip("-•").strip().strip(_MARKUP).strip()
        title = _LABEL.sub("", title)
        title = title.strip(_QUOTES).strip()
        title = title.rstrip(".:;,。").strip()
    title = " ".join(title.split())
    if not any(c.isalnum() for c in title) or len(title.split()) > TITLE_WORDS:
        return None
    return auto_title(title)


def estimate_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    """Tokens ``messages`` (and the ``tools`` sent with them) take at most, at
    ``CHARS_PER_TOKEN`` with what the chat template adds around each message (the
    memory budget's estimate)."""
    chars = sum(message_size(m) + MESSAGE_OVERHEAD for m in messages)
    chars += len(definitions_text(tools))
    return -(-chars // CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ChatEnd:
    """A call's chat as it ended, as a reply request would send it, for naming its
    session.

    ``messages`` are the request's messages, the system instruction first; ``window``
    is the context the model really got (``context_size`` is what every request asks
    for); ``think`` is the value the replies send, and ``tools`` the tools the last
    one sent (sent again, never run); ``tokens`` is how many tokens the chat takes, at
    most as far as can be told.
    """

    session_id: int
    model: str
    server: str | None
    context_size: int
    window: int
    keep_alive: int
    think: bool | None
    messages: list[dict]
    tokens: int
    tools: list[dict] | None = None


async def chat_end(session_id: int, llm: MemoryLLMService, context: LLMContext) -> ChatEnd | None:
    """What a call leaves for naming its session, taken as it ends: None while
    Ollama's cache is not known to hold the chat (``chat_cached``)."""
    if llm.chat_cached is None:
        return None
    settings = llm.settings
    model, server = settings.model, llm.server
    messages = await llm.chat_request(context.messages)
    prompt, reply = llm.chat_cached
    return ChatEnd(
        session_id=session_id,
        model=model,
        server=server,
        context_size=settings.context_size,
        window=llm.window,
        keep_alive=settings.keep_alive,
        think=llm.think.value(settings.reasoning, model, server),
        messages=messages,
        # Ollama's count of the last request and its reply (with any reasoning, so
        # rather more), or the estimate if the context grew since.
        tokens=max(prompt + reply, estimate_tokens(messages, llm.tools_sent)),
        tools=llm.tools_sent,
    )


def enough_to_name(messages: list[dict]) -> bool:
    """Whether a session with these stored messages has enough in it to name."""
    spoken = [m for m in messages if m["kind"] not in UNSAID_KINDS and m["content"].strip()]
    users = sum(m["role"] == "user" for m in spoken)
    replies = sum(m["role"] == "assistant" for m in spoken)
    return min(users, replies) >= MIN_USER_MESSAGES


class SessionNamer:
    """Names a session after a call on it, in the background (see the module).

    ``call_ended`` starts naming; ``cancel`` stops it when a call starts, or when
    anything else wants the model. ``naming`` is the session being named, if any.
    Failures are only logged: the session stays unnamed and is tried again after a
    later call.
    """

    def __init__(
        self,
        store: Storage,
        upstreams: Upstreams,
        instruction: str,
        *,
        timeout: float = TITLE_TIMEOUT,
    ) -> None:
        self.store = store
        self.upstreams = upstreams
        self.instruction = instruction
        self.timeout = timeout
        self.naming: int | None = None
        self._task: asyncio.Task | None = None

    def call_ended(self, end: ChatEnd | None) -> None:
        """A call has ended with this chat (None: one Ollama's cache does not hold)."""
        if end is None:
            return
        self.cancel()
        self.naming = end.session_id
        self._task = asyncio.create_task(self._name_logged(end))

    def cancel(self) -> None:
        """Stop naming now, if it runs; the session is named after a later call."""
        if self._task is not None and not self._task.done():
            logger.info(f"Session {self.naming}: naming stopped, the model is wanted")
            self._task.cancel()
        self.naming = None

    async def wait(self) -> None:
        """Wait for naming to end (tests)."""
        if self._task is not None:
            with suppress(asyncio.CancelledError):
                await self._task

    async def close(self) -> None:
        self.cancel()
        await self.wait()

    async def _name_logged(self, end: ChatEnd) -> None:
        try:
            await self.name(end)
        except Exception as e:
            logger.warning(
                f"Session {end.session_id}: naming failed, will retry after a later call: {e!r}"
            )
        finally:
            if self._task is asyncio.current_task():
                self.naming = None

    async def name(self, end: ChatEnd) -> str | None:
        """Ask the model for a title and give it to the session; the title, or None
        if the session was not named (and why is logged)."""
        sid = end.session_id
        if not (await self.store.app_settings())["name_sessions"]:
            return None  # turned off in the page
        session = await self.store.get_session(sid)
        if session is None or session["name"]:
            return None
        if not enough_to_name(await self.store.messages(sid)):
            logger.info(f"Session {sid}: too little said to name it yet")
            return None
        request = asked_at_end(end.messages, self.instruction)
        room = end.window - end.tokens - estimate_tokens(request[-1:])
        if room < TITLE_TOKENS:
            logger.info(
                f"Session {sid}: not named, no room in the context ({end.tokens} tokens of "
                f"{end.window} taken by the chat)"
            )
            return None
        loaded = await self.upstreams.loaded_context(end.model, end.server)
        if loaded != end.window:
            why = "not loaded" if loaded is None else f"loaded with {loaded} tokens of context"
            logger.info(f"Session {sid}: not named, {end.model} is {why} now")
            return None
        # Room for any reasoning first, not past the end of the window.
        predict = min(room, TITLE_TOKENS if end.think is False else REASONING_TOKENS)
        started = time.monotonic()
        text = await self.upstreams.chat(
            end.model,
            request,
            self.timeout,
            end.server,
            context_size=end.context_size,
            keep_alive=end.keep_alive,
            think=end.think,
            reply_tokens=predict,
            tools=end.tools,
        )
        title = clean_title(text)
        if title is None:
            logger.info(f"Session {sid}: not named, the answer held no title: {text[:200]!r}")
            return None
        if not await self.store.name_session(sid, title):
            return None  # named meanwhile, by the person
        logger.info(f"Session {sid} named “{title}” in {time.monotonic() - started:.1f}s")
        return title
