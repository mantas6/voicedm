"""FastAPI application: API routes and static files."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Protocol

import httpx
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.transports.smallwebrtc.connection import IceServer, SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
)
from starlette.datastructures import Headers
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Scope

from voicedm import __version__
from voicedm.config import (
    COMPACTION_KEEPS,
    COMPACTION_PROMPT_LENGTH,
    COMPACTIONS,
    CONTEXT_CHOICES,
    CONTEXT_MAX,
    DEFAULT_COMPACTION,
    DEFAULT_COMPACTION_KEEP,
    DEFAULT_COMPACTION_PROMPT,
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_NOISE_FILTER,
    DEFAULT_REASONING,
    DEFAULT_SILENCE_TIMEOUT,
    DEFAULT_STT_ENGINE,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VAD_LEVEL,
    DEFAULT_VAD_STOP_MS,
    KEEP_ALIVES,
    REASONINGS,
    SILENCE_TIMEOUTS,
    STT_ENGINES,
    VAD_LEVELS,
    VAD_STOP_PAUSES,
    Config,
)
from voicedm.context import model_limit, window_in_effect
from voicedm.context import resolve as resolve_context
from voicedm.host_memory import host_memory
from voicedm.memory import (
    ALREADY_RUNNING,
    NotCompacted,
    compact_session,
    effective_compaction_prompt,
    memory_budget,
    ollama_summariser,
    session_chat_summariser,
    session_instruction,
    stored_compaction_prompt,
)
from voicedm.naming import ChatEnd, SessionNamer
from voicedm.ollama_llm import Dropped, ThinkOption
from voicedm.photos import (
    DEFAULT_CAMERA_WORDING,
    DEFAULT_PHOTO_PROMPT,
    DEFAULT_PHOTO_WORDING,
    MAX_PHOTO_BYTES,
    PHOTO_CONTEXT,
    PHOTO_KEEP_ALIVES,
    PHOTO_PROMPT_LENGTH,
    PHOTO_WORDING_LENGTH,
    describe,
    effective_photo_prompt,
    explain_photo,
    no_description,
    own_text,
    picture_type,
    stored_photo_prompt,
    wording_problem,
    wrap,
)
from voicedm.random_messages import (
    MAX_GROUPS,
    PLACEMENTS,
    Group,
    GroupInvalid,
    check_group,
)
from voicedm.silence import (
    DEFAULT_SILENCE_MESSAGE,
    SILENCE_MESSAGE_LENGTH,
    effective_silence_message,
    stored_silence_message,
)
from voicedm.sound_tags import (
    DEFAULT_SOUND_TAG_PROMPT,
    SOUND_TAG_PROMPT_LENGTH,
    effective_sound_tag_prompt,
    stored_sound_tag_prompt,
)
from voicedm.storage import PHOTO, GroupNameTaken, NameTaken, Storage, ToolNameTaken
from voicedm.tools import (
    MAX_TOOLS,
    Tool,
    ToolInvalid,
    call_tool,
    check_tool,
    definitions_text,
    public,
    tool_set,
)
from voicedm.upstream import UpstreamError, Upstreams, explain

STATIC_DIR = Path(__file__).parent / "static"


class PageFiles(StaticFiles):
    """Static files that a browser checks for a new version on every load.

    Left to itself a browser decides from a file's modification time how long to keep
    using its copy, and tells versions apart by modification time and size. An
    installed package can give every file the same, very old modification time in
    every version, and the browser then keeps showing the old page after an update.
    So the browser is told to ask each time, and a file is identified by its content.
    """

    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = FileResponse(full_path, status_code=status_code, stat_result=stat_result)
        digest = hashlib.sha256(Path(full_path).read_bytes()).hexdigest()
        response.headers["etag"] = f'"{digest[:32]}"'
        response.headers["cache-control"] = "no-cache"
        del response.headers["last-modified"]
        if self.is_not_modified(response.headers, Headers(scope=scope)):
            return NotModifiedResponse(response.headers)
        return response


SettingsHandler = Callable[[dict[str, Any]], Awaitable[None]]
# (reason, message for the page, whether the page should call again)
EndHandler = Callable[[str, str | None, bool], Awaitable[None]]
# Text that goes to the model as the user's turn: typed, or (with the message kind
# ``storage.PHOTO``) the description of a photo, with the text shown and stored for it
TextHandler = Callable[[str, str | None, str | None], Awaitable[None]]
# A photo of the call is being described (True), or no longer (False)
PhotoHandler = Callable[[bool], None]
# Compact the call's session now: None once started, else why not
CompactHandler = Callable[[], Awaitable[str | None]]

# Seconds a call has to end once asked to (shutdown, replaced by a reconnect, taken
# over) before its task is cancelled outright.
END_TIMEOUT = 5.0
# What the page of a call that was taken over is told.
TAKEN_OVER = "This call was ended because a call was started in another tab or on another device."
# How many ids of calls ended by a take-over are remembered, so that their pages are
# told why should they try to reconnect.
TAKEN_OVER_KEPT = 16
# Seconds between looks for sessions that have not been used for too long, after the
# first look at startup.
PRUNE_INTERVAL = 3600.0


async def prune_sessions(
    store: Storage,
    max_age_days: int,
    in_call: Callable[[], int | None],
    now: datetime | None = None,
    keep_messages: int = 0,
) -> int:
    """Delete the sessions not used for ``max_age_days``, with their messages; return
    how many went.

    ``in_call`` gives the session a call is running on, which is kept however old it
    is: a call can go on for a while before its first message is saved. It is asked
    again for each session, as a call can start meanwhile. A session with at least
    ``keep_messages`` messages (silences and random messages left out) is kept however
    old it is too; 0 keeps none for that.
    """
    since = (now or datetime.now(UTC)) - timedelta(days=max_age_days)
    deleted = 0
    for session_id in await store.unused_sessions(since, keep_messages):
        if session_id != in_call() and await store.delete_session(session_id):
            deleted += 1
    if deleted:
        logger.info(f"Deleted {deleted} session(s) not used for {max_age_days} days")
    return deleted


class ActiveCall:
    """The running call: which session it is on, and a way into its pipeline.

    Settings changed while the pipeline is still being set up are kept and applied
    once the bot attaches. ``chat_ended`` gets the chat the call ended with, for
    naming the session.
    """

    def __init__(
        self, session_id: int, chat_ended: Callable[[ChatEnd | None], None] | None = None
    ) -> None:
        self.session_id = session_id
        self.chat_ended = chat_ended or (lambda end: None)
        self.pc_id: str | None = None
        # The context size (tokens) the call's requests send, as the bot resolved the
        # session's choice; None until it has.
        self.context_tokens: int | None = None
        self.task: asyncio.Task | None = None
        self._handler: SettingsHandler | None = None
        self._end: EndHandler | None = None
        self._text: TextHandler | None = None
        self._photo: PhotoHandler | None = None
        self._compact: CompactHandler | None = None
        self._pending: dict[str, Any] = {}

    async def update_settings(self, changes: dict[str, Any]) -> None:
        if self._handler is None:
            self._pending.update(changes)
        else:
            await self._handler(changes)

    async def attach(
        self,
        handler: SettingsHandler,
        end: EndHandler | None = None,
        text: TextHandler | None = None,
        photo: PhotoHandler | None = None,
        compact: CompactHandler | None = None,
    ) -> None:
        """Called by the bot once its pipeline can take settings changes."""
        self._handler = handler
        self._end = end
        self._text = text
        self._photo = photo
        self._compact = compact
        pending, self._pending = self._pending, {}
        if pending:
            await handler(pending)

    def detach(self) -> None:
        self._handler = None
        self._end = None
        self._text = None
        self._photo = None
        self._compact = None

    @property
    def takes_text(self) -> bool:
        """Whether the call can take text as the user's turn now (it is not being set
        up, and not over)."""
        return self._text is not None

    async def send_text(self, text: str, kind: str | None = None, shown: str | None = None) -> bool:
        """Give text to the call as the user's turn, typed or (``kind``) of another
        kind, shown and stored as ``shown`` if given (see ``bot.TurnRecorder.expect``);
        False if it cannot take it (still being set up, or over)."""
        if self._text is None:
            return False
        await self._text(text, kind, shown)
        return True

    def describing(self, on: bool) -> None:
        """A photo for the call is being described (the silence timer waits), or no
        longer."""
        if self._photo is not None:
            self._photo(on)

    async def compact(self) -> str | None:
        """Start compacting the call's session now: None once started, else why not,
        in plain words."""
        if self._compact is None:
            return "The call is still starting; try again in a moment."
        return await self._compact()

    async def end(self, reason: str, message: str | None = None, retry: bool = False) -> None:
        """End the call and wait for it to be over: through the pipeline, which tells
        the page first, else (or if that takes too long) by cancelling its task."""
        if self.task is None or self.task.done():
            return
        if self._end is not None:
            await self._end(reason, message, retry)
        else:
            self.task.cancel()
        done, _ = await asyncio.wait({self.task}, timeout=END_TIMEOUT)
        if not done:
            logger.warning(f"Call {self.pc_id} did not end in {END_TIMEOUT:g}s; cancelling it")
            self.task.cancel()
            await asyncio.wait({self.task}, timeout=END_TIMEOUT)


class CallBusy(Exception):
    def __init__(self, call: ActiveCall) -> None:
        super().__init__("a call is already active")
        self.call = call


class CallSlot:
    """The one call the server runs at a time.

    ``take`` checks and claims the slot in one step with no ``await`` in between, so
    concurrent offers cannot both get it. Whoever takes it must ``release`` it on
    every path: the offer handler if the call never starts, the call task's done
    callback otherwise.

    A take-over claims the slot at once with ``hand_over``, while the call it
    replaces is still ending, so that no other offer gets in meanwhile; take-overs
    hold ``turnover`` while they end that call, so they go one at a time.
    """

    def __init__(self) -> None:
        self.call: ActiveCall | None = None
        self.turnover = asyncio.Lock()
        # Ids of the calls lately ended by a take-over.
        self.taken_over: deque[str] = deque(maxlen=TAKEN_OVER_KEPT)

    def take(self, call: ActiveCall) -> None:
        if self.call is not None:
            raise CallBusy(self.call)
        self.call = call

    def hand_over(self, call: ActiveCall) -> ActiveCall | None:
        """Give the slot to ``call`` whoever holds it; return the call that did, for
        the caller to end. Its release then leaves the slot alone."""
        old, self.call = self.call, call
        return old

    def give_back(self, call: ActiveCall, old: ActiveCall) -> None:
        """Undo a hand-over whose old call did not end: it holds the slot again, and
        releases it once it does end."""
        if self.call is call:
            self.call = old

    def release(self, call: ActiveCall) -> None:
        if self.call is call:
            self.call = None


class Compactions:
    """Compactions the person asked for on sessions without a call: one at a time per
    session. A call starting on such a session stops it first (``stop``)."""

    def __init__(self) -> None:
        self._running: dict[int, tuple[asyncio.Task, asyncio.Event]] = {}

    def running(self, session_id: int) -> bool:
        return session_id in self._running

    def start(
        self, session_id: int, compact: Callable[[asyncio.Event], Awaitable[dict]]
    ) -> asyncio.Task:
        """Run ``compact`` (given the event that stops it) for ``session_id``; the
        caller has checked that none runs for it."""
        stop = asyncio.Event()
        task = asyncio.create_task(compact(stop))
        self._running[session_id] = (task, stop)
        task.add_done_callback(lambda _: self._running.pop(session_id, None))
        return task

    async def stop(self, session_id: int) -> None:
        """Stop the compaction of ``session_id``, if one runs, and wait until it is
        over: either its summary is stored or nothing is."""
        if session_id in self._running:
            task, stop = self._running[session_id]
            stop.set()
            await asyncio.wait({task})


class CallRunner(Protocol):
    """What the app needs from the bot; tests substitute a fake."""

    # The models (server, name) seen reasoning in calls since the server started.
    reasoned: set[tuple[str | None, str]]
    # The ``think`` values left out for a model (see ``ollama_llm.ThinkOption``).
    think_dropped: Dropped

    async def load(self) -> None: ...

    async def run(
        self,
        connection: SmallWebRTCConnection,
        upstreams: Upstreams,
        store: Storage,
        call: ActiveCall,
    ) -> None: ...


class Offer(BaseModel):
    sdp: str
    type: str
    session_id: int
    # The page reconnecting after a dropped call names that call: it is ended first
    # (the server may not have noticed the drop yet) instead of refusing the offer.
    replaces: str | None = None
    # The person chose to end the call running elsewhere (another tab or device) and
    # start this one: whatever call holds the slot is ended first.
    take_over: bool = False


# Characters of a system prompt, for a session's and a saved one alike.
PROMPT_LENGTH = 20000
# Characters of a session's name.
NAME_LENGTH = 100
# Characters of a message typed during a call; spaces around it are dropped, and
# something must be left.
MESSAGE_LENGTH = 2000
TypedText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MESSAGE_LENGTH)
]
# A saved prompt's name: spaces around it are dropped, and something must be left.
PromptName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


def offered_context_size(size: int) -> int:
    if size not in CONTEXT_CHOICES:
        sizes = ", ".join(str(size) for size in CONTEXT_CHOICES if size != CONTEXT_MAX)
        raise ValueError(
            f"the context size must be one of {sizes}, or {CONTEXT_MAX} for the model's largest"
        )
    return size


ContextSize = Annotated[StrictInt, AfterValidator(offered_context_size)]


def offered_keep_alive(seconds: int) -> int:
    if seconds not in KEEP_ALIVES:
        raise ValueError(f"the keep-alive time must be one of {', '.join(map(str, KEEP_ALIVES))}")
    return seconds


KeepAlive = Annotated[StrictInt, AfterValidator(offered_keep_alive)]


def offered_photo_keep_alive(seconds: int) -> int:
    if seconds not in PHOTO_KEEP_ALIVES:
        choices = ", ".join(map(str, PHOTO_KEEP_ALIVES))
        raise ValueError(f"the photo model's keep-alive time must be one of {choices}")
    return seconds


PhotoKeepAlive = Annotated[StrictInt, AfterValidator(offered_photo_keep_alive)]


def offered_vad_stop(milliseconds: int) -> int:
    if milliseconds not in VAD_STOP_PAUSES:
        raise ValueError(
            f"the speech pause must be one of {', '.join(map(str, VAD_STOP_PAUSES))} ms"
        )
    return milliseconds


VadStop = Annotated[StrictInt, AfterValidator(offered_vad_stop)]


def offered_vad_level(level: str) -> str:
    if level not in VAD_LEVELS:
        raise ValueError(f"the speech detection must be one of {', '.join(VAD_LEVELS)}")
    return level


VadLevel = Annotated[StrictStr, AfterValidator(offered_vad_level)]


def offered_silence_timeout(seconds: int) -> int:
    if seconds not in SILENCE_TIMEOUTS:
        raise ValueError(
            f"the silence timer must be one of {', '.join(map(str, SILENCE_TIMEOUTS))} s"
        )
    return seconds


SilenceTimeout = Annotated[StrictInt, AfterValidator(offered_silence_timeout)]


def known_stt_engine(engine: str) -> str:
    if engine not in STT_ENGINES:
        raise ValueError(f"the speech recognition must be one of {', '.join(STT_ENGINES)}")
    return engine


SttEngine = Annotated[StrictStr, AfterValidator(known_stt_engine)]


def offered_reasoning(reasoning: str) -> str:
    if reasoning not in REASONINGS:
        raise ValueError(f"the reasoning must be one of {', '.join(REASONINGS)}")
    return reasoning


Reasoning = Annotated[StrictStr, AfterValidator(offered_reasoning)]


def known_compaction(how: str) -> str:
    if how not in COMPACTIONS:
        raise ValueError(f"the compaction must be one of {', '.join(COMPACTIONS)}")
    return how


CompactionHow = Annotated[StrictStr, AfterValidator(known_compaction)]


def offered_compaction_keep(count: int) -> int:
    if count not in COMPACTION_KEEPS:
        raise ValueError(
            f"the messages kept must be one of {', '.join(map(str, COMPACTION_KEEPS))}"
        )
    return count


CompactionKeep = Annotated[StrictInt, AfterValidator(offered_compaction_keep)]


class NewPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: PromptName
    text: str = Field(max_length=PROMPT_LENGTH)


class PromptPatch(BaseModel):
    """Fields to change; as for sessions, an explicit null is rejected."""

    model_config = ConfigDict(extra="forbid")

    name: PromptName = Field(default=None)
    text: str = Field(default=None, max_length=PROMPT_LENGTH)


class TypedMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: TypedText


def offered_placement(placement: str) -> str:
    if placement not in PLACEMENTS:
        raise ValueError(f"a random message goes {' or '.join(PLACEMENTS)} the user's message")
    return placement


class AppSettings(BaseModel):
    """The settings of the app as a whole to change: ``name_sessions``, whether the
    model names a session without a name after a call."""

    model_config = ConfigDict(extra="forbid")

    name_sessions: StrictBool | None = None
    # Whether the tools that are on are used at all (each keeps its own switch).
    tools: StrictBool | None = None
    # Whether random messages go with the user's (each group keeps its own switch), and
    # where: right "before" the user's message or right "after" it.
    random_messages: StrictBool | None = None
    random_placement: Annotated[StrictStr, AfterValidator(offered_placement)] | None = None


# What a group of random messages is sent as (see ``random_messages.check_group``).
GROUP_FIELDS = {"name", "chance", "messages", "enabled"}
# What a tool is sent as (see ``tools.check_tool``).
TOOL_FIELDS = {"name", "description", "method", "url", "parameters", "headers", "enabled"}


class ToolTry(BaseModel):
    """A tool to try: as it stands in the page (``tool``), its ``id`` if it is saved,
    so the headers it leaves blank keep their saved values, and example
    ``arguments``."""

    model_config = ConfigDict(extra="forbid")

    tool: dict[str, Any]
    id: StrictInt | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class PhotoSettings(BaseModel):
    """The photo settings to change, of the app (not of a session). ``model`` null
    chooses none (photos cannot be sent); one sent needs its Ollama ``server``.
    ``prompt``, ``wording`` and ``camera_wording`` null, empty or the built-in text
    are stored as null, the built-in one; a wording needs ``photos.DESCRIPTION`` in it
    once."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(default=None, min_length=1, max_length=200)
    server: str = Field(default=None, min_length=1, max_length=200)
    prompt: str | None = Field(default=None, max_length=PHOTO_PROMPT_LENGTH)
    # Seconds a photo model other than the call's own stays loaded after a
    # description; one of ``PHOTO_KEEP_ALIVES`` (0: unloaded at once).
    keep_alive: PhotoKeepAlive = Field(default=None)
    # Whether the photo model reasons first: "default", "on" or "off" (``REASONINGS``).
    reasoning: Reasoning = Field(default=None)
    # What the chat model gets with a description, for a photo sent and for one taken
    # by itself in continuous mode (see ``photos.wrap``).
    wording: str | None = Field(default=None, max_length=PHOTO_WORDING_LENGTH)
    camera_wording: str | None = Field(default=None, max_length=PHOTO_WORDING_LENGTH)


# The owner's wordings of a photo for the chat model, by setting, with the built-in ones.
PHOTO_WORDINGS = {"wording": DEFAULT_PHOTO_WORDING, "camera_wording": DEFAULT_CAMERA_WORDING}


class NewSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Session whose settings to copy; by default the most recently used one.
    copy_from: int | None = None


class SessionPatch(BaseModel):
    """Fields to change. ``None`` defaults are never validated, so an explicit null is
    rejected (except for ``prompt_id``, where null means none, and
    ``sound_tag_prompt`` and ``silence_message``, where it means the built-in one); an
    empty system prompt is a valid prompt (no system message)."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(default=None, min_length=1, max_length=200)
    # The Ollama server (its name) the model is on; sent with the model. A model
    # without one is looked for on every server when it is used.
    ollama_server: str = Field(default=None, min_length=1, max_length=200)
    voice: str = Field(default=None, min_length=1, max_length=200)
    # The Chatterbox server (its name) the session speaks with. Sent alone, the voice
    # stays if that server offers it, else gives way to one it does.
    chatterbox_server: str = Field(default=None, min_length=1, max_length=200)
    system_prompt: str = Field(default=None, max_length=PROMPT_LENGTH)
    # Voice actions such as *laughs* as sounds instead of reading them out.
    expressions: StrictBool = Field(default=None)
    # Tokens of context Ollama loads the model with; one of ``CONTEXT_SIZES``, or
    # ``CONTEXT_MAX`` for the largest the model was made for (see ``context``).
    context_size: ContextSize = Field(default=None)
    # Seconds Ollama keeps the model loaded after a request, -1 for no limit; one of
    # ``KEEP_ALIVES``.
    keep_alive: KeepAlive = Field(default=None)
    # Milliseconds of silence after which voice detection ends a piece of the user's
    # speech; one of ``VAD_STOP_PAUSES``.
    vad_stop_ms: VadStop = Field(default=None)
    # How easily voice detection takes a sound for the user's speech; one of
    # ``VAD_LEVELS``, "normal" being Pipecat's defaults. Also during a call.
    vad_level: VadLevel = Field(default=None)
    # The speech recogniser of the session's calls, one of ``STT_ENGINES`` that this
    # server runs; a change applies from the next call.
    stt_engine: SttEngine = Field(default=None)
    # Whether the session's calls take noise out of the caller's audio on the server
    # (RNNoise), before speech is detected and recognised; also during a call. Only
    # where the server has the library (``Config.noise_filter``).
    noise_filter: StrictBool = Field(default=None)
    # Seconds the user may say nothing after a reply before the model is told so, 0
    # for never; one of ``SILENCE_TIMEOUTS``.
    silence_timeout: SilenceTimeout = Field(default=None)
    # The session's own text the model gets for the silence; null, empty or the
    # built-in text is stored as null, which stands for the built-in one. A call
    # sends a new one the next time the timer fires.
    silence_message: str | None = Field(default=None, max_length=SILENCE_MESSAGE_LENGTH)
    # Whether the model is asked to reason before it answers: "default" (not asked
    # either way), "on" or "off"; one of ``REASONINGS``.
    reasoning: Reasoning = Field(default=None)
    # Whether the model is asked for Chatterbox's sound tags: the instruction for them
    # goes at the end of the system prompt, and the tags it writes are cleaned for the
    # voice. Separate from ``expressions``.
    sound_tags: StrictBool = Field(default=None)
    # The session's own instruction for them; null, empty or the built-in text is
    # stored as null, which stands for the built-in one.
    sound_tag_prompt: str | None = Field(default=None, max_length=SOUND_TAG_PROMPT_LENGTH)
    # The saved prompt the system prompt was picked from or saved as; null for none.
    # The page keeps it so that it can offer to save the text over that prompt.
    prompt_id: StrictInt | None = None
    # How the session's summary is written: "separate" (a request of its own) or
    # "chat" (asked at the end of the call's chat); one of ``COMPACTIONS``.
    compaction: CompactionHow = Field(default=None)
    # How many of the newest messages a compaction keeps word for word, -1 for about
    # the newer half; one of ``COMPACTION_KEEPS``.
    compaction_keep: CompactionKeep = Field(default=None)
    # The session's own instruction for a summary in the chat; null, empty or the
    # built-in text is stored as null, which stands for the built-in one.
    compaction_prompt: str | None = Field(default=None, max_length=COMPACTION_PROMPT_LENGTH)
    # The session's name, as the person typed it; null or empty clears it, and the
    # title is then the last message until the model names the session again.
    name: str | None = Field(default=None, max_length=NAME_LENGTH)


def create_app(
    config: Config | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    bot: CallRunner | None = None,
) -> FastAPI:
    """Build the app.

    ``transport`` replaces the network for upstream calls and ``bot`` replaces the voice
    pipeline (and its model loading) in tests.
    """
    config = config or Config.from_env()
    if bot is None:
        from voicedm.bot import Bot

        bot = Bot(config)

    ice_servers = [IceServer(urls=config.stun_url)] if config.stun_url else None
    webrtc = SmallWebRTCRequestHandler(ice_servers=ice_servers)
    slot = CallSlot()
    compactions = Compactions()

    def in_call() -> int | None:
        return slot.call.session_id if slot.call else None

    async def prune(store: Storage) -> None:
        try:
            await prune_sessions(
                store,
                config.session_max_age_days,
                in_call,
                keep_messages=config.session_keep_messages,
            )
        except Exception:
            logger.exception("Deleting unused sessions failed")

    async def prune_now_and_then(store: Storage) -> None:
        while True:
            await asyncio.sleep(PRUNE_INTERVAL)
            await prune(store)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = Storage.in_dir(config.data_dir)
        pruning: asyncio.Task | None = None
        await bot.load()
        try:
            if config.session_max_age_days:  # 0 keeps every session
                await prune(app.state.store)
                pruning = asyncio.create_task(prune_now_and_then(app.state.store))
            async with httpx.AsyncClient(transport=transport) as client:
                app.state.upstreams = Upstreams(
                    config.ollama_servers,
                    config.chatterbox_servers,
                    client,
                    tts_timeout=config.tts_timeout,
                    tool_transport=transport,
                )
                app.state.namer = SessionNamer(
                    app.state.store, app.state.upstreams, config.title_prompt
                )
                yield
                # Shutting down: end a running call (the page is told to call again
                # once the server is back) and wait a bounded time for it.
                if slot.call:
                    await slot.call.end("shutdown", "The server is restarting.", retry=True)
                await app.state.namer.close()
                await webrtc.close()
        finally:
            if pruning:
                pruning.cancel()
                with suppress(asyncio.CancelledError):
                    await pruning
            app.state.store.close()

    app = FastAPI(title="voicedm", version=__version__, lifespan=lifespan)
    app.state.config = config

    def upstreams_of(request: Request) -> Upstreams:
        return request.app.state.upstreams

    def store_of(request: Request) -> Storage:
        return request.app.state.store

    def namer_of(request: Request) -> SessionNamer:
        return request.app.state.namer

    def active_call(session_id: int) -> ActiveCall | None:
        call = slot.call
        return call if call and call.session_id == session_id else None

    def with_call_state(session: dict) -> dict:
        """A session as the page gets it: whether a call runs on it, the sound tag
        instruction, the silence message and the instruction for a summary in the
        chat in use and the built-in ones, for their Reset buttons, and whether a
        compaction asked for without a call runs on it."""
        return {
            **session,
            "in_call": active_call(session["id"]) is not None,
            "sound_tag_prompt_effective": effective_sound_tag_prompt(session["sound_tag_prompt"]),
            "sound_tag_prompt_default": DEFAULT_SOUND_TAG_PROMPT,
            "silence_message_effective": effective_silence_message(session["silence_message"]),
            "silence_message_default": DEFAULT_SILENCE_MESSAGE,
            "compaction_prompt_effective": effective_compaction_prompt(
                session["compaction_prompt"]
            ),
            "compaction_prompt_default": DEFAULT_COMPACTION_PROMPT,
            "compacting": compactions.running(session["id"]),
        }

    async def existing_session(request: Request, session_id: int) -> dict:
        session = await store_of(request).get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"No session {session_id}")
        return session

    @app.get("/api/health")
    async def health(request: Request, chatterbox: bool = False) -> dict:
        """Liveness, whether Ollama answers, the running call, the session being
        named after a call (``naming``), the speech recognisers this server runs, and
        whether it can take noise out of the caller's audio (``noise_filter``).

        ``upstreams.ollama`` is true while at least one Ollama server answers;
        ``ollama_servers`` has each server's answer, by name. ``chatterbox_servers``
        names the Chatterbox servers, in the configured order; whether they answer
        (each one's value, and ``upstreams.chatterbox`` for any of them) is only asked
        with ``?chatterbox=true``, else it is null: the page polls this, and must not
        keep a voice server that is stopped when left alone running.
        """
        call = {"session_id": slot.call.session_id} if slot.call else None
        named = namer_of(request).naming
        upstreams, servers, voice_servers = await upstreams_of(request).health(chatterbox)
        return {
            "status": "ok",
            "upstreams": upstreams,
            "ollama_servers": servers,
            "chatterbox_servers": voice_servers,
            "call": call,
            "naming": {"session_id": named} if named is not None else None,
            "stt_engines": list(config.stt_engines),
            "noise_filter": config.noise_filter,
            "tools": config.tools,
        }

    @app.get("/api/models")
    async def models(request: Request) -> list[dict]:
        """The models of each Ollama server, in the configured order, each with what
        helps to choose one and whether it is loaded (see ``Upstreams.describe_models``).
        ``reasoned`` says whether a call since the server started saw the model reason,
        which one that its server does not list as able to may do all the same. A
        server that cannot be asked is listed with no models and the reason, so the
        others stay usable."""
        upstreams = upstreams_of(request)
        listings = await upstreams.list_all_models(details=True)
        return [
            {"server": name, "models": [], "error": explain(listing, upstreams.service(name))}
            if isinstance(listing, UpstreamError)
            else {
                "server": name,
                "models": [
                    {**model, "reasoned": (name, model["name"]) in bot.reasoned}
                    for model in listing
                ],
                "error": None,
            }
            for name, listing in listings.items()
        ]

    @app.get("/api/voices")
    async def voices(request: Request, server: str | None = None) -> list[str]:
        """The voices of one Chatterbox server (``server``, its name; by default the
        first). Only that one is asked: each voice server asked would be started if
        it is stopped while nobody needs it."""
        upstreams = upstreams_of(request)
        if server is not None and server not in upstreams.chatterbox:
            raise HTTPException(status_code=404, detail=f"No voice server is called “{server}”.")
        try:
            return await upstreams.list_voices(server)
        except UpstreamError as e:
            where = server or upstreams.first_voice_server
            logger.warning(f"Listing the voices of {where} failed: {e}")
            raise HTTPException(
                status_code=502, detail=explain(e, upstreams.voice_service(server))
            ) from e

    def kept_for_length(session: dict) -> bool:
        """Whether the session is long enough never to be deleted for not being used
        (false while unused sessions are not deleted at all)."""
        keep = config.session_keep_messages
        return bool(config.session_max_age_days and keep and session["message_count"] >= keep)

    @app.get("/api/sessions")
    async def list_sessions(request: Request) -> list[dict]:
        """All sessions, most recently used first, each with ``message_count``,
        ``in_call`` and ``kept``: whether it is long enough never to be deleted for not
        being used (see ``VOICEDM_SESSION_KEEP_MESSAGES``)."""
        return [
            {**with_call_state(s), "kept": kept_for_length(s)}
            for s in await store_of(request).list_sessions()
        ]

    @app.post("/api/sessions", status_code=201)
    async def new_session(request: Request, body: NewSession | None = None) -> dict:
        """A new, empty session with the settings of ``copy_from``, else of the most
        recently used session, else the configured or first available model and voice
        and the default system prompt."""
        store = store_of(request)
        if body and body.copy_from is not None:
            source = await existing_session(request, body.copy_from)
        else:
            source = await store.latest_session()
        expressions, context_size, prompt_id = False, DEFAULT_CONTEXT_SIZE, None
        keep_alive, vad_stop_ms = DEFAULT_KEEP_ALIVE, DEFAULT_VAD_STOP_MS
        stt_engine, silence_timeout = DEFAULT_STT_ENGINE, DEFAULT_SILENCE_TIMEOUT
        silence_message, noise_filter = None, DEFAULT_NOISE_FILTER
        reasoning, sound_tags, sound_tag_text = DEFAULT_REASONING, False, None
        vad_level = DEFAULT_VAD_LEVEL
        compaction = {
            "compaction": DEFAULT_COMPACTION,
            "compaction_keep": DEFAULT_COMPACTION_KEEP,
            "compaction_prompt": None,
        }
        upstreams = upstreams_of(request)
        if source:
            model, voice, prompt = source["model"], source["voice"], source["system_prompt"]
            server, expressions = source["ollama_server"], source["expressions"]
            # The voice server the source speaks with, so the copy speaks as it does.
            voice_server = upstreams.voice_server(source["chatterbox_server"])
            context_size, prompt_id = source["context_size"], source["prompt_id"]
            keep_alive, vad_stop_ms = source["keep_alive"], source["vad_stop_ms"]
            silence_timeout, reasoning = source["silence_timeout"], source["reasoning"]
            sound_tags, sound_tag_text = source["sound_tags"], source["sound_tag_prompt"]
            silence_message, noise_filter = source["silence_message"], source["noise_filter"]
            compaction = {name: source[name] for name in compaction}
            vad_level = source["vad_level"]
            # A recogniser this server no longer runs is not passed on.
            if source["stt_engine"] in config.stt_engines:
                stt_engine = source["stt_engine"]
        else:
            try:
                model, server = await upstreams.resolve_model(config.default_model)
            except UpstreamError as e:
                raise HTTPException(status_code=503, detail=explain(e, upstreams.service())) from e
            voice_server = upstreams.first_voice_server
            try:
                voice = await upstreams.resolve_voice(config.default_voice, voice_server)
            except UpstreamError as e:
                detail = explain(e, upstreams.voice_service(voice_server))
                raise HTTPException(status_code=503, detail=detail) from e
            prompt = DEFAULT_SYSTEM_PROMPT
        session = await store.create_session(
            model,
            voice,
            prompt,
            expressions=expressions,
            ollama_server=server,
            chatterbox_server=voice_server,
            context_size=context_size,
            keep_alive=keep_alive,
            vad_stop_ms=vad_stop_ms,
            vad_level=vad_level,
            stt_engine=stt_engine,
            noise_filter=noise_filter,
            silence_timeout=silence_timeout,
            silence_message=silence_message,
            reasoning=reasoning,
            sound_tags=sound_tags,
            sound_tag_prompt=sound_tag_text,
            prompt_id=prompt_id,
            **compaction,
        )
        return {**with_call_state(session), "messages": []}

    @app.get("/api/sessions/{session_id}")
    async def get_session(request: Request, session_id: int) -> dict:
        session = await existing_session(request, session_id)
        messages = await store_of(request).messages(session_id)
        return {**with_call_state(session), "messages": messages}

    @app.get("/api/sessions/{session_id}/context")
    async def session_context(request: Request, session_id: int) -> dict:
        """The session's context size as its requests send it: ``context_size`` (the
        choice, ``CONTEXT_MAX`` for Max), ``tokens`` (what the requests send: during
        a call on the session, the call's own number; else what the choice comes to
        now), ``limit`` (the largest context the session's model was made for, as its
        server reports it, or null) and ``problem`` (why it could not be found, in
        plain words, or null). With Max and no limit, ``tokens`` is the fallback.

        And how full it is: ``window`` (what the requests really get, less than
        ``tokens`` for a model made for less) and ``usage`` (the session's
        ``context_usage``: what its last finished reply took; null before one), with
        ``compacted``, whether messages were folded into the summary since."""
        session = await existing_session(request, session_id)
        upstreams = upstreams_of(request)
        model = session["model"]
        server = await upstreams.resolve_server(model, session["ollama_server"])
        found = await model_limit(upstreams, model, server)
        choice = session["context_size"]
        tokens = found.tokens if choice == CONTEXT_MAX else choice
        call = active_call(session_id)
        if call is not None and call.context_tokens is not None:
            tokens = call.context_tokens
        # Read again: a reply may have ended while the model's server was asked.
        session = await existing_session(request, session_id)
        usage = session["context_usage"]
        window = window_in_effect(tokens, found.limit, usage, model, server)
        if usage is not None:
            usage = {**usage, "compacted": usage["summary_upto"] != session["summary_upto"]}
        return {
            "context_size": choice,
            "tokens": tokens,
            "limit": found.limit,
            "problem": found.problem,
            "window": window,
            "usage": usage,
        }

    @app.patch("/api/sessions/{session_id}")
    async def patch_session(request: Request, session_id: int, body: SessionPatch) -> dict:
        """Change settings; a call running on the session picks them up from its next
        turn, except the speech recogniser, which applies from the next call, and noise
        suppression, which switches at once.

        A model is checked on the server sent with it, or without one on all of them
        (and the server is then found when the model is used). A server sent alone
        moves the session's model there.

        A voice is checked on the Chatterbox server sent with it, else on the
        session's. A Chatterbox server sent alone keeps the voice if it offers it, else
        gives the session the configured default voice if it offers that, else its
        first voice (the answer has the voice the session got).

        When the model or its server changes, the model the session used is unloaded
        from its server at once (before a call loads the new one), unless the running
        call of another session uses it there too.
        """
        current = await existing_session(request, session_id)
        changes = body.model_dump(exclude_unset=True)
        upstreams = upstreams_of(request)
        server = changes.get("ollama_server")
        if server is not None and server not in upstreams.ollama:
            raise HTTPException(status_code=422, detail=f"No Ollama server is called “{server}”.")
        voice_server = changes.get("chatterbox_server")
        if voice_server is not None and voice_server not in upstreams.chatterbox:
            raise HTTPException(
                status_code=422, detail=f"No voice server is called “{voice_server}”."
            )
        speaking_with = upstreams.voice_server(current["chatterbox_server"])
        engine = changes.get("stt_engine")
        if engine is not None and engine not in config.stt_engines:
            raise HTTPException(
                status_code=422, detail=f"This server cannot run {engine.capitalize()}."
            )
        if changes.get("noise_filter") and not config.noise_filter:
            raise HTTPException(
                status_code=422, detail="This server cannot take noise out of your audio."
            )
        if "model" in changes and server is None:
            changes["ollama_server"] = None
        if "sound_tag_prompt" in changes:
            changes["sound_tag_prompt"] = stored_sound_tag_prompt(changes["sound_tag_prompt"])
        if "silence_message" in changes:
            changes["silence_message"] = stored_silence_message(changes["silence_message"])
        if "compaction_prompt" in changes:
            changes["compaction_prompt"] = stored_compaction_prompt(changes["compaction_prompt"])
        if "name" in changes:
            changes["name"] = " ".join((changes["name"] or "").split()) or None
        problem = None
        if "model" in changes or server is not None:
            problem = await upstreams.check_model(changes.get("model", current["model"]), server)
        if problem is None and "voice" in changes:
            problem = await upstreams.check_voice(changes["voice"], voice_server or speaking_with)
        elif problem is None and voice_server is not None and voice_server != speaking_with:
            voice, problem = await upstreams.voice_on(
                voice_server, current["voice"], config.default_voice
            )
            if voice != current["voice"]:
                logger.info(
                    f"Session {session_id}: {voice_server} does not offer the voice "
                    f"{current['voice']}; it now speaks with {voice}"
                )
                changes["voice"] = voice
        if problem:
            raise HTTPException(status_code=422, detail=problem)
        switching = "model" in changes or "ollama_server" in changes
        if switching:
            before = (
                current["model"],
                await upstreams.resolve_server(current["model"], current["ollama_server"]),
            )
        store = store_of(request)
        # A saved prompt deleted meanwhile (from another page, say) is no longer the
        # session's; that does not stop the rest of the change.
        if changes.get("prompt_id") is not None and not await store.get_prompt(
            changes["prompt_id"]
        ):
            changes["prompt_id"] = None
        try:
            session = await store.update_session(session_id, **changes)
        except sqlite3.IntegrityError:  # deleted just now
            changes["prompt_id"] = None
            session = await store.update_session(session_id, **changes)
        call = active_call(session_id)
        # Which saved prompt the text came from and the name are nothing to the call,
        # and the speech recogniser is the one it started with.
        changes.pop("prompt_id", None)
        changes.pop("name", None)
        changes.pop("stt_engine", None)
        # The voice server only matters to the call when it is another one.
        if changes.get("chatterbox_server") == speaking_with:
            del changes["chatterbox_server"]
        if switching:
            # A new model goes with the server it is on (found now if none was sent),
            # as a running call may have to move to it.
            server = await upstreams.resolve_server(session["model"], session["ollama_server"])
            changes.update(model=session["model"], ollama_server=server)
            if (session["model"], server) != before:
                await release(request, session_id, *before)
        if call and changes:
            await call.update_settings(changes)
        messages = await store.messages(session_id)
        return {**with_call_state(session), "messages": messages}

    async def release(request: Request, session_id: int, model: str, server: str) -> None:
        """Unload ``model`` from ``server``, which session ``session_id`` has just left,
        unless the running call of another session uses it there: that call would
        have to load it again."""
        upstreams, running = upstreams_of(request), slot.call
        if running and running.session_id != session_id:
            other = await store_of(request).get_session(running.session_id)
            if other and other["model"] == model:
                where = await upstreams.resolve_server(other["model"], other["ollama_server"])
                if where == server:
                    logger.info(f"Keeping {model} on {server} loaded: another call uses it")
                    return
        await upstreams.release(model, server)

    @app.post("/api/sessions/{session_id}/messages", status_code=204)
    async def type_message(request: Request, session_id: int, body: TypedMessage) -> Response:
        """A message typed during a call: the call running on the session takes it
        as the user's turn, as if it had been spoken, and answers by voice."""
        await existing_session(request, session_id)
        call = active_call(session_id)
        if call is None or not await call.send_text(body.text):
            raise HTTPException(status_code=409, detail="No call is running on this session.")
        return Response(status_code=204)

    # -- photos --

    async def photo_settings(request: Request) -> dict:
        """The photo settings as the page gets them: the photo model and its Ollama
        server (null for none), the owner's prompt (null for the built-in one), the
        prompt in use and the built-in one, how long the model stays loaded after a
        description (seconds) and the times that can be chosen, whether it reasons
        first ("default", "on" or "off"), the wordings the chat model gets a
        description in (each as the prompt), and the largest photo taken (bytes)."""
        stored = await store_of(request).photo_settings()
        wordings = {}
        for key, default in PHOTO_WORDINGS.items():
            wordings |= {
                key: stored[key],
                f"{key}_effective": stored[key] or default,
                f"{key}_default": default,
            }
        return {
            "model": stored["model"],
            "server": stored["server"],
            "prompt": stored["prompt"],
            "prompt_effective": effective_photo_prompt(stored["prompt"]),
            "prompt_default": DEFAULT_PHOTO_PROMPT,
            "keep_alive": stored["keep_alive"],
            "keep_alives": list(PHOTO_KEEP_ALIVES),
            "reasoning": stored["reasoning"],
            **wordings,
            "max_bytes": MAX_PHOTO_BYTES,
        }

    @app.get("/api/app-settings")
    async def get_app_settings(request: Request) -> dict:
        return await store_of(request).app_settings()

    @app.patch("/api/app-settings")
    async def patch_app_settings(request: Request, body: AppSettings) -> dict:
        changes = body.model_dump(exclude_none=True)
        await store_of(request).set_app_settings(**changes)
        if changes.get("name_sessions") is False:
            namer_of(request).cancel()  # a title being written is not wanted any more
        return await store_of(request).app_settings()

    @app.get("/api/photo-settings")
    async def get_photo_settings(request: Request) -> dict:
        return await photo_settings(request)

    @app.patch("/api/photo-settings")
    async def patch_photo_settings(request: Request, body: PhotoSettings) -> dict:
        """Choose the photo model (only one that can see), or none, and change the
        photo prompt, keep-alive, reasoning and wordings. A model on a server that
        cannot be asked right now is taken. A wording without ``photos.DESCRIPTION``
        in it once is refused (422), and so is all of the change with it."""
        changes = body.model_dump(exclude_unset=True)
        for key in PHOTO_WORDINGS:
            problem = wording_problem(changes.get(key))
            if problem:
                raise HTTPException(status_code=422, detail=problem)
        values: dict[str, str | None] = {}
        upstreams = upstreams_of(request)
        if "server" in changes and "model" not in changes:
            raise HTTPException(status_code=422, detail="Send the model with its server.")
        model = changes.get("model")
        if "model" in changes and model is None:
            values.update(model=None, server=None)
        elif model is not None:
            server = changes.get("server")
            if server is None:
                raise HTTPException(status_code=422, detail="Send the server the model is on.")
            if server not in upstreams.ollama:
                raise HTTPException(
                    status_code=422, detail=f"No Ollama server is called “{server}”."
                )
            sees = await upstreams.sees(model, server)
            if sees is False:
                raise HTTPException(
                    status_code=422,
                    detail=f"The model “{model}” cannot see pictures, so it cannot describe "
                    "photos.",
                )
            if sees is None:
                problem = await upstreams.check_model(model, server)
                if problem:
                    raise HTTPException(status_code=422, detail=problem)
            values.update(model=model, server=server)
        if "prompt" in changes:
            values["prompt"] = stored_photo_prompt(changes["prompt"])
        for key in ("keep_alive", "reasoning"):
            if key in changes:
                values[key] = changes[key]
        for key, default in PHOTO_WORDINGS.items():
            if key in changes:
                values[key] = own_text(changes[key], default)
        await store_of(request).set_photo_settings(**values)
        return await photo_settings(request)

    async def read_picture(request: Request) -> bytes:
        """The picture in the request's body: a JPEG or PNG of at most
        ``MAX_PHOTO_BYTES``. It is only ever held in memory."""
        too_big = HTTPException(
            status_code=413,
            detail=f"The picture is too big: at most {MAX_PHOTO_BYTES // (1024 * 1024)} MB "
            "is taken.",
        )
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_PHOTO_BYTES:
            raise too_big
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_PHOTO_BYTES:
                raise too_big
        if picture_type(bytes(data[:8])) is None:
            raise HTTPException(
                status_code=415,
                detail="That is not a picture that can be sent: send a JPEG or PNG.",
            )
        return bytes(data)

    @app.post("/api/sessions/{session_id}/photos")
    async def send_photo(request: Request, session_id: int, continuous: bool = False) -> dict:
        """A photo sent during a call (the body: a JPEG or PNG): the photo model
        describes it, and the call takes the description as the user's turn, as for
        a typed message, marked as a photo (see ``photos``). The description is
        answered with. ``continuous``: the page took it by itself after the bot's
        reply, and the chat model is told so (the continuous wording). The chat model
        gets the description in the owner's wording as it is now; the message is
        stored in the built-in one, with the text the model got as its context text
        (see ``photos._WRAPPED``).

        A photo model that is the call's own model on its server keeps the call's
        context size and keep-alive time, so the model is not reloaded; another one
        gets ``PHOTO_CONTEXT`` and the photo settings' ``keep_alive``."""
        session = await existing_session(request, session_id)
        call = active_call(session_id)
        if call is None or not call.takes_text:
            raise HTTPException(status_code=409, detail="No call is running on this session.")
        settings = await photo_settings(request)
        model, server = settings["model"], settings["server"]
        upstreams = upstreams_of(request)
        if model is None or server not in upstreams.ollama:
            raise HTTPException(
                status_code=409,
                detail="No model is chosen to describe photos. Choose one in Settings, "
                "on the Model tab.",
            )
        picture = await read_picture(request)
        chat_server = await upstreams.resolve_server(session["model"], session["ollama_server"])
        own = (server, model) == (chat_server, session["model"])
        # The call's own model keeps the number the call sends, so it is not reloaded.
        size = PHOTO_CONTEXT
        if own:
            size = (
                call.context_tokens
                or (await resolve_context(upstreams, session["context_size"], model, server)).tokens
            )
        call.describing(True)
        try:
            description = await describe(
                upstreams,
                server,
                model,
                settings["prompt_effective"],
                picture,
                context_size=size,
                keep_alive=session["keep_alive"] if own else settings["keep_alive"],
                reasoning=settings["reasoning"],
            )
        except UpstreamError as e:
            logger.warning(f"Describing a photo with {model} on {server} failed: {e}")
            raise HTTPException(
                status_code=502, detail=explain_photo(e, upstreams.service(server), model)
            ) from None
        finally:
            call.describing(False)
        if not description:
            raise HTTPException(
                status_code=502, detail=no_description(model, settings["reasoning"])
            )
        # A call that reconnected meanwhile is another one, on the same session.
        call = active_call(session_id)
        wording = settings["camera_wording_effective" if continuous else "wording_effective"]
        text = wrap(description, continuous=continuous, wording=wording)
        shown = wrap(description, continuous=continuous)
        if call is None or not await call.send_text(text, PHOTO, shown):
            raise HTTPException(
                status_code=409, detail="The call ended before the photo was described."
            )
        return {"description": description}

    @app.post("/api/sessions/{session_id}/compact", response_model=None)
    async def compact(request: Request, session_id: int) -> dict | JSONResponse:
        """Compact the session now, as its settings say, whatever the budget.

        During a call the call's own fold starts (202, ``{"state": "started"}``); the
        page hears how it goes over the call, as for any fold. Without a call the
        summary is written here, and the answer is the stored ``summary`` and
        ``summary_upto`` with how many messages were ``folded`` and ``kept``. 409
        with the reason in plain words when there is too little to compact or a
        compaction runs already; 502 when the model failed.
        """
        session = await existing_session(request, session_id)
        upstreams, store = upstreams_of(request), store_of(request)
        server = await upstreams.resolve_server(session["model"], session["ollama_server"])
        # Checked after the last wait, so that nothing can start on it in between.
        call = active_call(session_id)
        if call is not None or compactions.running(session_id):
            reason = await call.compact() if call else ALREADY_RUNNING
            if reason:
                raise HTTPException(status_code=409, detail=reason)
            return JSONResponse(status_code=202, content={"state": "started"})
        think = ThinkOption(dropped=bot.think_dropped, reasoned=bot.reasoned)
        # The number the next call on the session will send, once for both the
        # request and the budget: so the model is not reloaded for the summary, and
        # it folds to fit what the call will have.
        size = await resolve_context(upstreams, session["context_size"], session["model"], server)
        summarise = ollama_summariser(
            upstreams,
            lambda: session["model"],
            config.summary_prompt,
            config.summary_timeout,
            lambda: server,
            lambda: size.tokens,
            lambda: session["keep_alive"],
            lambda: session["reasoning"],
            think,
        )
        # The tools a call on the session would send now: the chat's prompt has them.
        tools = await tool_set(store) if config.tools else None
        if tools is not None and await upstreams.uses_tools(session["model"], server) is False:
            tools = None
        definitions = tools.definitions if tools is not None else None
        in_chat = session_chat_summariser(
            upstreams,
            session,
            server,
            think,
            config.summary_timeout,
            context_size=size.tokens,
            tools=definitions,
        )
        budget = memory_budget(
            size.tokens, session_instruction(session) + definitions_text(definitions)
        )
        # A title being written would hold the model up: named after a later call.
        namer_of(request).cancel()
        task = compactions.start(
            session_id,
            lambda stop: compact_session(
                store, session, summarise, in_chat, budget, stop, upstreams.service(server)
            ),
        )
        try:
            # Not cancelled with the request: the summary is stored all the same.
            result = await asyncio.shield(task)
        except NotCompacted as e:
            raise HTTPException(status_code=502 if e.failed else 409, detail=e.message) from e
        return {"state": "done", **result}

    @app.post("/api/models/unload")
    async def unload_models(request: Request) -> list[dict]:
        """Unload every model each Ollama server has loaded, also those other programs
        loaded. For each server, in the configured order: the models unloaded and,
        if not all could be or the server could not be asked, why. A running call
        loads its model again for its next reply."""
        upstreams = upstreams_of(request)
        results = await upstreams.unload_all()
        return [
            {
                "server": name,
                "unloaded": unloaded,
                "error": explain(error, upstreams.service(name)) if error else None,
            }
            for name, (unloaded, error) in results.items()
        ]

    @app.get("/api/memory")
    async def memory(request: Request) -> dict:
        """Memory in use, read-only. ``servers``: for each Ollama server, in the
        configured order, the models it has loaded (see ``Upstreams.loaded_memory``)
        or why they could not be listed. ``host``: the memory of the machine voicedm
        runs on and of voicedm itself (see ``host_memory``). Ollama does not report
        its own machine's memory, so there is nothing of that here."""
        upstreams = upstreams_of(request)
        answers, host = await asyncio.gather(upstreams.memory_all(), asyncio.to_thread(host_memory))
        servers = [
            {"server": name, "models": [], "error": explain(answer, upstreams.service(name))}
            if isinstance(answer, UpstreamError)
            else {"server": name, "models": answer, "error": None}
            for name, answer in answers.items()
        ]
        return {"servers": servers, "host": host}

    def name_taken(e: NameTaken) -> HTTPException:
        return HTTPException(
            status_code=409, detail=f"A saved prompt is already called “{e.name}”."
        )

    async def existing_prompt(request: Request, prompt_id: int) -> dict:
        prompt = await store_of(request).get_prompt(prompt_id)
        if prompt is None:
            raise HTTPException(status_code=404, detail=f"No saved prompt {prompt_id}")
        return prompt

    @app.get("/api/prompts")
    async def list_prompts(request: Request) -> list[dict]:
        """The saved system prompts, by name. A session keeps its own copy of the text
        it uses, so changing these never changes a session."""
        return await store_of(request).list_prompts()

    @app.post("/api/prompts", status_code=201)
    async def new_prompt(request: Request, body: NewPrompt) -> dict:
        try:
            return await store_of(request).create_prompt(body.name, body.text)
        except NameTaken as e:
            raise name_taken(e) from None

    @app.patch("/api/prompts/{prompt_id}")
    async def patch_prompt(request: Request, prompt_id: int, body: PromptPatch) -> dict:
        await existing_prompt(request, prompt_id)
        try:
            prompt = await store_of(request).update_prompt(
                prompt_id, **body.model_dump(exclude_unset=True)
            )
        except NameTaken as e:
            raise name_taken(e) from None
        if prompt is None:  # deleted meanwhile
            raise HTTPException(status_code=404, detail=f"No saved prompt {prompt_id}")
        return prompt

    @app.delete("/api/prompts/{prompt_id}", status_code=204)
    async def delete_prompt(request: Request, prompt_id: int) -> Response:
        if not await store_of(request).delete_prompt(prompt_id):
            raise HTTPException(status_code=404, detail=f"No saved prompt {prompt_id}")
        return Response(status_code=204)

    # -- tools --

    def tools_on() -> None:
        if not config.tools:
            raise HTTPException(
                status_code=404, detail="Tools are turned off on this server (VOICEDM_TOOLS)."
            )

    def tool_invalid(e: ToolInvalid) -> HTTPException:
        return HTTPException(status_code=422, detail=e.message)

    def tool_taken(e: ToolNameTaken) -> HTTPException:
        return HTTPException(status_code=409, detail=f"A tool is already called “{e.name}”.")

    async def existing_tool(request: Request, tool_id: int) -> Tool:
        tool = await store_of(request).get_tool(tool_id)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"No tool {tool_id}")
        return tool

    def fields_of(body: Any, known: set[str] = TOOL_FIELDS, what: str = "tool") -> dict[str, Any]:
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail=f"Send the {what} as a JSON object.")
        unknown = set(body) - known
        if unknown:
            raise HTTPException(
                status_code=422, detail=f"Unknown fields: {', '.join(sorted(unknown))}."
            )
        return body

    @app.get("/api/tools")
    async def list_tools(request: Request) -> list[dict]:
        """The tools, by name, with their headers by name only: a header's value is
        never given back once saved."""
        tools_on()
        return [public(tool) for tool in await store_of(request).list_tools()]

    @app.post("/api/tools", status_code=201)
    async def new_tool(request: Request, body: Annotated[Any, Body()]) -> dict:
        """Add a tool: ``name``, ``description``, ``method``, ``url``, ``parameters``
        (``name``, ``type``, ``description``, ``required``), ``headers`` (``name``,
        ``value``) and ``enabled``. 422 with the reason in plain words if it cannot
        be saved, 409 if another tool has its name."""
        tools_on()
        try:
            tool = check_tool(fields_of(body))
            created = await store_of(request).create_tool(tool, limit=MAX_TOOLS)
        except ToolInvalid as e:
            raise tool_invalid(e) from None
        except ToolNameTaken as e:
            raise tool_taken(e) from None
        if created is None:
            raise HTTPException(status_code=409, detail=f"There can be at most {MAX_TOOLS} tools.")
        return public(created)

    @app.patch("/api/tools/{tool_id}")
    async def patch_tool(request: Request, tool_id: int, body: Annotated[Any, Body()]) -> dict:
        """Change some of a tool's fields. A header sent without a value (or with a
        blank one) keeps the value it has; a header left out of ``headers`` goes."""
        tools_on()
        stored = await existing_tool(request, tool_id)
        try:
            tool = check_tool(fields_of(body), stored)
            updated = await store_of(request).update_tool(tool)
        except ToolInvalid as e:
            raise tool_invalid(e) from None
        except ToolNameTaken as e:
            raise tool_taken(e) from None
        if updated is None:  # deleted meanwhile
            raise HTTPException(status_code=404, detail=f"No tool {tool_id}")
        return public(updated)

    @app.delete("/api/tools/{tool_id}", status_code=204)
    async def delete_tool(request: Request, tool_id: int) -> Response:
        tools_on()
        if not await store_of(request).delete_tool(tool_id):
            raise HTTPException(status_code=404, detail=f"No tool {tool_id}")
        return Response(status_code=204)

    @app.post("/api/tools/try")
    async def try_tool(request: Request, body: ToolTry) -> dict:
        """Make a tool's request as the model would, with ``arguments``, and give what
        the model would get. ``tool`` is the tool as it stands in the page, saved or
        not; with ``id``, the headers it does not give a value keep the saved ones."""
        tools_on()
        stored = await existing_tool(request, body.id) if body.id is not None else None
        fields = fields_of(body.tool)
        if not str(fields.get("name") or "").strip():
            fields = {**fields, "name": "tool"}  # not saved, so a name is not needed yet
        try:
            tool = check_tool(fields, stored)
        except ToolInvalid as e:
            raise tool_invalid(e) from None
        result = await call_tool(
            tool, body.arguments, transport=upstreams_of(request).tool_transport
        )
        return {
            **result.info(),
            "result": result.text,
            "cut": result.cut,
            "method": result.method,
            "url": result.url,
        }

    # -- random messages --

    def group_invalid(e: GroupInvalid) -> HTTPException:
        return HTTPException(status_code=422, detail=e.message)

    def group_taken(e: GroupNameTaken) -> HTTPException:
        return HTTPException(status_code=409, detail=f"A group is already called “{e.name}”.")

    def no_group(group_id: int) -> HTTPException:
        return HTTPException(status_code=404, detail=f"No group {group_id}")

    def group_fields(body: Any) -> dict[str, Any]:
        return fields_of(body, GROUP_FIELDS, "group")

    async def existing_group(request: Request, group_id: int) -> Group:
        group = await store_of(request).get_random_group(group_id)
        if group is None:
            raise no_group(group_id)
        return group

    @app.get("/api/random-groups")
    async def list_random_groups(request: Request) -> list[dict]:
        """The groups of random messages, by name (see ``random_messages``)."""
        return [group.as_dict() for group in await store_of(request).list_random_groups()]

    @app.post("/api/random-groups", status_code=201)
    async def new_random_group(request: Request, body: Annotated[Any, Body()]) -> dict:
        """Add a group: ``name``, ``chance`` (percent, a whole number), ``messages`` (a
        list of texts) and ``enabled``. 422 with the reason in plain words if it cannot
        be saved, 409 if another group has its name."""
        try:
            group = check_group(group_fields(body))
            created = await store_of(request).create_random_group(group, limit=MAX_GROUPS)
        except GroupInvalid as e:
            raise group_invalid(e) from None
        except GroupNameTaken as e:
            raise group_taken(e) from None
        if created is None:
            raise HTTPException(
                status_code=409, detail=f"There can be at most {MAX_GROUPS} groups."
            )
        return created.as_dict()

    @app.patch("/api/random-groups/{group_id}")
    async def patch_random_group(
        request: Request, group_id: int, body: Annotated[Any, Body()]
    ) -> dict:
        """Change some of a group's fields; ``messages`` replaces them all. A call
        draws from the group as it is now from the user's next message; what was sent
        before stays as it was."""
        stored = await existing_group(request, group_id)
        try:
            group = check_group(group_fields(body), stored)
            updated = await store_of(request).update_random_group(group)
        except GroupInvalid as e:
            raise group_invalid(e) from None
        except GroupNameTaken as e:
            raise group_taken(e) from None
        if updated is None:  # deleted meanwhile
            raise no_group(group_id)
        return updated.as_dict()

    @app.delete("/api/random-groups/{group_id}", status_code=204)
    async def delete_random_group(request: Request, group_id: int) -> Response:
        if not await store_of(request).delete_random_group(group_id):
            raise no_group(group_id)
        return Response(status_code=204)

    @app.post("/api/offer")
    async def offer(request: Request, body: Offer) -> dict[str, Any]:
        """Start a call on a session: the SDP answer to the page's offer.

        Only one call runs at a time; another offer gets 409 with the session the
        running call is on, unless it takes the running call over (``take_over``).
        """
        await existing_session(request, body.session_id)
        upstreams, store = upstreams_of(request), store_of(request)
        if body.replaces and slot.call and slot.call.pc_id == body.replaces:
            logger.info(f"Call {body.replaces} is replaced by a reconnecting client")
            await slot.call.end("replaced")
        namer = namer_of(request)

        def chat_ended(end: ChatEnd | None) -> None:
            # Not if another call has started meanwhile (or taken this one over): it
            # wants the model.
            if slot.call in (None, call):
                namer.call_ended(end)

        call = ActiveCall(body.session_id, chat_ended)
        if body.take_over:
            await take_over(store, call)
        else:
            try:
                slot.take(call)
            except CallBusy as busy:
                detail = await busy_detail(store, busy, body.replaces)
                raise HTTPException(status_code=409, detail=detail) from None
        # A title being written would hold the model up: the session is named after a
        # later call instead.
        namer.cancel()

        async def start_call(connection: SmallWebRTCConnection) -> None:
            if slot.call is not call:
                # Taken over while its offer was being answered: it never starts.
                await connection.disconnect()
                return
            call.pc_id = connection.pc_id
            call.task = asyncio.create_task(bot.run(connection, upstreams, store, call))
            call.task.add_done_callback(finished)

        def finished(task: asyncio.Task) -> None:
            slot.release(call)
            if not task.cancelled() and task.exception():
                logger.opt(exception=task.exception()).error(f"Call {call.pc_id} failed")

        try:
            # A compaction asked for without a call stops, or ends storing its
            # summary, before the call reads the session.
            await compactions.stop(body.session_id)
            answer = await webrtc.handle_web_request(
                SmallWebRTCRequest(sdp=body.sdp, type=body.type), start_call
            )
            if slot.call is not call:
                raise HTTPException(status_code=409, detail=taken_over_detail())
            if call.task is None:
                raise HTTPException(status_code=500, detail="The call could not be started")
        except BaseException as e:
            release_or_cancel(call)
            if isinstance(e, Exception) and not isinstance(e, HTTPException):
                logger.warning(f"Offer for session {body.session_id} failed: {e!r}")
                raise HTTPException(status_code=400, detail=f"Invalid offer: {e}") from e
            raise
        return answer

    def release_or_cancel(call: ActiveCall) -> None:
        """Undo a call whose offer failed: the slot is released by the call's task
        when it ends, else here."""
        if call.task is not None:
            call.task.cancel()
        else:
            slot.release(call)

    async def take_over(store: Storage, call: ActiveCall) -> None:
        """Give ``call`` the slot, ending the call that holds it the way a call is
        ended cleanly; the slot is ``call``'s meanwhile. Of take-overs at once, the
        last one wins: each ends the call before it, also one still being set up."""
        async with slot.turnover:
            old = slot.hand_over(call)
            if old is None:
                return
            if old.pc_id:
                slot.taken_over.append(old.pc_id)
            logger.info(
                f"Call {old.pc_id or '(being set up)'} on session {old.session_id} is "
                f"taken over by a call on session {call.session_id}"
            )
            await old.end("taken-over", TAKEN_OVER)
            if old.task is not None and not old.task.done():
                logger.error(f"Call {old.pc_id} did not end; the take-over is refused")
                slot.give_back(call, old)
                title = await session_title(store, old.session_id)
                raise HTTPException(
                    status_code=503,
                    detail={
                        "message": f"The call on “{title}” did not end. Try again in a moment.",
                        "session_id": old.session_id,
                    },
                )

    def taken_over_detail() -> dict:
        """Why an offer or a reconnect is refused: its call was taken over."""
        session_id = slot.call.session_id if slot.call else None
        return {"message": TAKEN_OVER, "session_id": session_id, "taken_over": True}

    async def session_title(store: Storage, session_id: int) -> str:
        session = await store.get_session(session_id)
        return (session or {}).get("title") or "an untitled session"

    async def busy_detail(store: Storage, busy: CallBusy, replaces: str | None = None) -> dict:
        """Why an offer is refused: the call running elsewhere, and its session's
        title for the page to ask whether to take it over. A reconnect of a call that
        was taken over is told so instead."""
        if replaces and replaces in slot.taken_over:
            return taken_over_detail()
        session_id = busy.call.session_id
        title = await session_title(store, session_id)
        return {
            "message": f"A call is already active on “{title}”. Hang up there first.",
            "session_id": session_id,
            "title": title,
        }

    app.mount("/", PageFiles(directory=STATIC_DIR, html=True), name="static")
    return app
