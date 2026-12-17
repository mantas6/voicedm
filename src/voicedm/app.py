"""FastAPI application: API routes and static files."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Protocol

import httpx
from fastapi import FastAPI, HTTPException, Request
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
from starlette.responses import FileResponse, Response
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Scope

from voicedm import __version__
from voicedm.config import (
    CONTEXT_SIZES,
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_FAST_PROVIDER,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_REASONING,
    DEFAULT_SILENCE_TIMEOUT,
    DEFAULT_STT_ENGINE,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_VAD_STOP_MS,
    KEEP_ALIVES,
    REASONING_LABELS,
    REASONINGS,
    SILENCE_TIMEOUTS,
    STT_ENGINES,
    VAD_STOP_PAUSES,
    Config,
    Secret,
)
from voicedm.host_memory import host_memory
from voicedm.openrouter import (
    MAX_KEY_LENGTH,
    KeyFile,
    OpenRouterBackend,
    clean_key,
    explain_openrouter,
    key_hint,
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
from voicedm.storage import NameTaken, Storage
from voicedm.upstream import CHATTERBOX, OPENROUTER, UpstreamError, Upstreams, explain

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
# Text the user typed, to go to the model as their turn
TextHandler = Callable[[str], Awaitable[None]]

# Seconds a call has to end once asked to (shutdown, replaced by a reconnect) before
# its task is cancelled outright.
END_TIMEOUT = 5.0
# Seconds between looks for sessions that have not been used for too long, after the
# first look at startup.
PRUNE_INTERVAL = 3600.0


async def prune_sessions(
    store: Storage,
    max_age_days: int,
    in_call: Callable[[], int | None],
    now: datetime | None = None,
) -> int:
    """Delete the sessions not used for ``max_age_days``, with their messages; return
    how many went.

    ``in_call`` gives the session a call is running on, which is kept however old it
    is: a call can go on for a while before its first message is saved. It is asked
    again for each session, as a call can start meanwhile.
    """
    since = (now or datetime.now(UTC)) - timedelta(days=max_age_days)
    deleted = 0
    for session_id in await store.unused_sessions(since):
        if session_id != in_call() and await store.delete_session(session_id):
            deleted += 1
    if deleted:
        logger.info(f"Deleted {deleted} session(s) not used for {max_age_days} days")
    return deleted


class ActiveCall:
    """The running call: which session it is on, and a way into its pipeline.

    Settings changed while the pipeline is still being set up are kept and applied
    once the bot attaches.
    """

    def __init__(self, session_id: int) -> None:
        self.session_id = session_id
        self.pc_id: str | None = None
        self.task: asyncio.Task | None = None
        self._handler: SettingsHandler | None = None
        self._end: EndHandler | None = None
        self._text: TextHandler | None = None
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
    ) -> None:
        """Called by the bot once its pipeline can take settings changes."""
        self._handler = handler
        self._end = end
        self._text = text
        pending, self._pending = self._pending, {}
        if pending:
            await handler(pending)

    def detach(self) -> None:
        self._handler = None
        self._end = None
        self._text = None

    async def send_text(self, text: str) -> bool:
        """Give typed text to the call as the user's turn; False if it cannot take
        it (still being set up, or over)."""
        if self._text is None:
            return False
        await self._text(text)
        return True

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
    """

    def __init__(self) -> None:
        self.call: ActiveCall | None = None

    def take(self, call: ActiveCall) -> None:
        if self.call is not None:
            raise CallBusy(self.call)
        self.call = call

    def release(self, call: ActiveCall) -> None:
        if self.call is call:
            self.call = None


class CallRunner(Protocol):
    """What the app needs from the bot; tests substitute a fake."""

    # The models (server, name) seen reasoning in calls since the server started.
    reasoned: set[tuple[str | None, str]]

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


# Characters of a system prompt, for a session's and a saved one alike.
PROMPT_LENGTH = 20000
# Characters of a message typed during a call; spaces around it are dropped, and
# something must be left.
MESSAGE_LENGTH = 2000
TypedText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MESSAGE_LENGTH)
]
# A saved prompt's name: spaces around it are dropped, and something must be left.
PromptName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


def offered_context_size(size: int) -> int:
    if size not in CONTEXT_SIZES:
        raise ValueError(f"the context size must be one of {', '.join(map(str, CONTEXT_SIZES))}")
    return size


ContextSize = Annotated[StrictInt, AfterValidator(offered_context_size)]


def offered_keep_alive(seconds: int) -> int:
    if seconds not in KEEP_ALIVES:
        raise ValueError(f"the keep-alive time must be one of {', '.join(map(str, KEEP_ALIVES))}")
    return seconds


KeepAlive = Annotated[StrictInt, AfterValidator(offered_keep_alive)]


def offered_vad_stop(milliseconds: int) -> int:
    if milliseconds not in VAD_STOP_PAUSES:
        raise ValueError(
            f"the speech pause must be one of {', '.join(map(str, VAD_STOP_PAUSES))} ms"
        )
    return milliseconds


VadStop = Annotated[StrictInt, AfterValidator(offered_vad_stop)]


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


class NewKey(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Checked by ``openrouter.clean_key``, which says what is wrong in plain words;
    # this only stops a value far too long to be looked at.
    key: StrictStr = Field(max_length=MAX_KEY_LENGTH * 4)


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
    # The LLM server (its name) the model is on; sent with the model. A model
    # without one is looked for on every server when it is used.
    llm_server: str = Field(default=None, min_length=1, max_length=200)
    voice: str = Field(default=None, min_length=1, max_length=200)
    system_prompt: str = Field(default=None, max_length=PROMPT_LENGTH)
    # Voice actions such as *laughs* as sounds instead of reading them out.
    expressions: StrictBool = Field(default=None)
    # Tokens of context Ollama loads the model with; one of ``CONTEXT_SIZES``.
    context_size: ContextSize = Field(default=None)
    # Seconds Ollama keeps the model loaded after a request, -1 for no limit; one of
    # ``KEEP_ALIVES``.
    keep_alive: KeepAlive = Field(default=None)
    # Milliseconds of silence after which voice detection ends a piece of the user's
    # speech; one of ``VAD_STOP_PAUSES``.
    vad_stop_ms: VadStop = Field(default=None)
    # The speech recogniser of the session's calls, one of ``STT_ENGINES`` that this
    # server runs; a change applies from the next call.
    stt_engine: SttEngine = Field(default=None)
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
    # Whether a server that picks among providers (OpenRouter) is asked for the one
    # that answers first (``provider.sort: "latency"``).
    fast_provider: StrictBool = Field(default=None)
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

    def in_call() -> int | None:
        return slot.call.session_id if slot.call else None

    async def prune(store: Storage) -> None:
        try:
            await prune_sessions(store, config.session_max_age_days, in_call)
        except Exception:
            logger.exception("Deleting unused sessions failed")

    async def prune_now_and_then(store: Storage) -> None:
        while True:
            await asyncio.sleep(PRUNE_INTERVAL)
            await prune(store)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = Storage.in_dir(config.data_dir)
        key_file = KeyFile.in_dir(config.data_dir)
        app.state.key_file = key_file
        seeded = await app.state.store.seed_models(config.openrouter_models)
        if seeded:
            logger.info(f"Saved the configured OpenRouter models: {', '.join(seeded)}")
        pruning: asyncio.Task | None = None
        await bot.load()
        try:
            if config.session_max_age_days:  # 0 keeps every session
                await prune(app.state.store)
                pruning = asyncio.create_task(prune_now_and_then(app.state.store))
            async with httpx.AsyncClient(transport=transport) as client:
                # Always there, offered only while a key is stored.
                openrouter = OpenRouterBackend(
                    client,
                    await asyncio.to_thread(key_file.load),
                    config.openrouter_url,
                    allow_data_collection=config.openrouter_allow_data_collection,
                    saved=app.state.store,
                )
                app.state.openrouter = openrouter
                app.state.upstreams = Upstreams(
                    config.ollama_servers,
                    config.chatterbox_url,
                    client,
                    tts_timeout=config.tts_timeout,
                    backends=[openrouter],
                )
                if not app.state.upstreams.backends:
                    logger.warning(
                        "No LLM server: no Ollama server is configured and no OpenRouter "
                        "key is stored. Add a key in Settings."
                    )
                yield
                # Shutting down: end a running call (the page is told to call again
                # once the server is back) and wait a bounded time for it.
                if slot.call:
                    await slot.call.end("shutdown", "The server is restarting.", retry=True)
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

    def openrouter_of(request: Request) -> OpenRouterBackend:
        return request.app.state.openrouter

    def store_of(request: Request) -> Storage:
        return request.app.state.store

    def active_call(session_id: int) -> ActiveCall | None:
        call = slot.call
        return call if call and call.session_id == session_id else None

    def with_call_state(session: dict) -> dict:
        """A session as the page gets it: whether a call runs on it, and the sound tag
        instruction and the silence message in use and the built-in ones, for their
        Reset buttons."""
        return {
            **session,
            "in_call": active_call(session["id"]) is not None,
            "sound_tag_prompt_effective": effective_sound_tag_prompt(session["sound_tag_prompt"]),
            "sound_tag_prompt_default": DEFAULT_SOUND_TAG_PROMPT,
            "silence_message_effective": effective_silence_message(session["silence_message"]),
            "silence_message_default": DEFAULT_SILENCE_MESSAGE,
        }

    async def existing_session(request: Request, session_id: int) -> dict:
        session = await store_of(request).get_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"No session {session_id}")
        return session

    @app.get("/api/health")
    async def health(request: Request, chatterbox: bool = False) -> dict:
        """Liveness, whether Ollama answers, the running call, and the speech
        recognisers this server runs.

        ``upstreams.ollama`` is true while at least one Ollama server answers;
        ``ollama_servers`` has each server's answer, by name. ``llm_servers`` has
        every LLM server offered now, by name: each Ollama server's answer, and true
        for OpenRouter while a key is stored (it is never asked: nothing goes to
        OpenRouter by itself); ``openrouter_key`` says whether one is. Whether
        Chatterbox answers (``upstreams.chatterbox``) is only asked with
        ``?chatterbox=true``, else it is null: the page polls this, and must not keep
        a voice server that is stopped when left alone running.
        """
        call = {"session_id": slot.call.session_id} if slot.call else None
        all_upstreams = upstreams_of(request)
        upstreams, servers = await all_upstreams.health(chatterbox)
        return {
            "status": "ok",
            "upstreams": upstreams,
            "ollama_servers": servers,
            "llm_servers": all_upstreams.llm_health(servers),
            "openrouter_key": openrouter_of(request).present,
            "call": call,
            "stt_engines": list(config.stt_engines),
        }

    @app.get("/api/models")
    async def models(request: Request) -> list[dict]:
        """The models of each LLM server offered, in the configured order (Ollama
        servers, then OpenRouter's saved models while a key is stored), each with what
        helps to choose one and whether it is loaded (see ``Upstreams.describe_models``).
        Each server says its ``kind`` (``ollama``, ``openrouter``) and what it ``can``
        (its capabilities, such as ``warm_up`` and ``unload``).
        ``reasoned`` says whether a call since the server started saw the model reason,
        which one that its server does not list as able to may do all the same. A
        server that cannot be asked is listed with no models and the reason, so the
        others stay usable."""
        upstreams = upstreams_of(request)
        listings = await upstreams.list_all_models(details=True)

        def kind(name: str) -> dict:
            backend = upstreams.backend(name)
            return {"kind": backend.kind, "can": sorted(backend.capabilities)}

        return [
            {
                "server": name,
                **kind(name),
                "models": [],
                "error": explain(listing, upstreams.service(name)),
            }
            if isinstance(listing, UpstreamError)
            else {
                "server": name,
                **kind(name),
                "models": [
                    {**model, "reasoned": (name, model["name"]) in bot.reasoned}
                    for model in listing
                ],
                "error": None,
            }
            for name, listing in listings.items()
        ]

    @app.get("/api/voices")
    async def voices(request: Request) -> list[str]:
        try:
            return await upstreams_of(request).list_voices()
        except UpstreamError as e:
            logger.warning(f"Listing voices failed: {e}")
            raise HTTPException(status_code=502, detail=explain(e, CHATTERBOX)) from e

    @app.get("/api/sessions")
    async def list_sessions(request: Request) -> list[dict]:
        return [with_call_state(s) for s in await store_of(request).list_sessions()]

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
        silence_message = None
        reasoning, sound_tags, sound_tag_text = DEFAULT_REASONING, False, None
        fast_provider = DEFAULT_FAST_PROVIDER
        if source:
            model, voice, prompt = source["model"], source["voice"], source["system_prompt"]
            server, expressions = source["llm_server"], source["expressions"]
            context_size, prompt_id = source["context_size"], source["prompt_id"]
            keep_alive, vad_stop_ms = source["keep_alive"], source["vad_stop_ms"]
            silence_timeout, reasoning = source["silence_timeout"], source["reasoning"]
            sound_tags, sound_tag_text = source["sound_tags"], source["sound_tag_prompt"]
            silence_message, fast_provider = source["silence_message"], source["fast_provider"]
            # A recogniser this server no longer runs is not passed on.
            if source["stt_engine"] in config.stt_engines:
                stt_engine = source["stt_engine"]
        else:
            upstreams = upstreams_of(request)
            try:
                model, server = await upstreams.resolve_model(config.default_model)
            except UpstreamError as e:
                raise HTTPException(status_code=503, detail=explain(e, upstreams.service())) from e
            try:
                voice = await upstreams.resolve_voice(config.default_voice)
            except UpstreamError as e:
                raise HTTPException(status_code=503, detail=explain(e, CHATTERBOX)) from e
            prompt = DEFAULT_SYSTEM_PROMPT
        session = await store.create_session(
            model,
            voice,
            prompt,
            expressions=expressions,
            llm_server=server,
            context_size=context_size,
            keep_alive=keep_alive,
            vad_stop_ms=vad_stop_ms,
            stt_engine=stt_engine,
            silence_timeout=silence_timeout,
            silence_message=silence_message,
            reasoning=reasoning,
            fast_provider=fast_provider,
            sound_tags=sound_tags,
            sound_tag_prompt=sound_tag_text,
            prompt_id=prompt_id,
        )
        return {**with_call_state(session), "messages": []}

    @app.get("/api/sessions/{session_id}")
    async def get_session(request: Request, session_id: int) -> dict:
        session = await existing_session(request, session_id)
        messages = await store_of(request).messages(session_id)
        return {**with_call_state(session), "messages": messages}

    @app.patch("/api/sessions/{session_id}")
    async def patch_session(request: Request, session_id: int, body: SessionPatch) -> dict:
        """Change settings; a call running on the session picks them up from its next
        turn, except the speech recogniser, which applies from the next call.

        A model is checked on the server sent with it, or without one on all of them
        (and the server is then found when the model is used). A server sent alone
        moves the session's model there.

        When the model or its server changes, the model the session used is unloaded
        from its server at once (before a call loads the new one), unless the running
        call of another session uses it there too.
        """
        current = await existing_session(request, session_id)
        changes = body.model_dump(exclude_unset=True)
        upstreams = upstreams_of(request)
        server = changes.get("llm_server")
        if server is not None and server not in upstreams.backends:
            if server in upstreams.known:  # OpenRouter, without a key
                model = changes.get("model", current["model"])
                error = UpstreamError("no OpenRouter key is stored", "nokey")
                raise HTTPException(status_code=422, detail=explain(error, OPENROUTER, model))
            raise HTTPException(status_code=422, detail=f"No Ollama server is called “{server}”.")
        engine = changes.get("stt_engine")
        if engine is not None and engine not in config.stt_engines:
            raise HTTPException(
                status_code=422, detail=f"This server cannot run {engine.capitalize()}."
            )
        if "model" in changes and server is None:
            changes["llm_server"] = None
        if "sound_tag_prompt" in changes:
            changes["sound_tag_prompt"] = stored_sound_tag_prompt(changes["sound_tag_prompt"])
        if "silence_message" in changes:
            changes["silence_message"] = stored_silence_message(changes["silence_message"])
        problem = None
        if "model" in changes or server is not None:
            problem = await upstreams.check_model(changes.get("model", current["model"]), server)
        if problem is None and "voice" in changes:
            problem = await upstreams.check_voice(changes["voice"])
        if problem:
            raise HTTPException(status_code=422, detail=problem)
        notice = await check_reasoning(upstreams, current, changes)
        switching = "model" in changes or "llm_server" in changes
        if switching:
            before = (
                current["model"],
                await upstreams.resolve_server(current["model"], current["llm_server"]),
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
        # Which saved prompt the text came from is nothing to the call, and the speech
        # recogniser is the one it started with.
        changes.pop("prompt_id", None)
        changes.pop("stt_engine", None)
        if switching:
            # A new model goes with the server it is on (found now if none was sent),
            # as a running call may have to move to it.
            server = await upstreams.resolve_server(session["model"], session["llm_server"])
            changes.update(model=session["model"], llm_server=server)
            if (session["model"], server) != before:
                await release(request, session_id, *before)
        if call and changes:
            await call.update_settings(changes)
        messages = await store.messages(session_id)
        return {**with_call_state(session), "messages": messages, "notice": notice}

    async def check_reasoning(upstreams: Upstreams, current: dict, changes: dict) -> dict | None:
        """Whether the session's model, as changed, offers its Reasoning setting, as
        changed. A setting sent with the change that the model does not offer is
        refused (422); one the session had, which a new model does not offer, goes
        back to Model default, and the page gets a notice (key ``think``) saying so."""
        if "reasoning" not in changes and not ({"model", "llm_server"} & changes.keys()):
            return None
        model = changes.get("model", current["model"])
        stored = changes.get("llm_server", current["llm_server"])
        wanted = changes.get("reasoning", current["reasoning"])
        if wanted == DEFAULT_REASONING:
            return None
        server = await upstreams.resolve_server(model, stored)
        choices = await upstreams.reasoning_choices(model, server)
        if wanted in choices:
            return None
        label = REASONING_LABELS.get(wanted, wanted)
        if "reasoning" in changes:
            raise HTTPException(
                status_code=422, detail=f"The model “{model}” does not take Reasoning “{label}”."
            )
        changes["reasoning"] = DEFAULT_REASONING
        return {
            "key": "think",
            "message": f"The model “{model}” does not take Reasoning “{label}”, so "
            "Reasoning is back to Model default.",
        }

    async def release(request: Request, session_id: int, model: str, server: str) -> None:
        """Unload ``model`` from ``server``, which session ``session_id`` has just left,
        unless the running call of another session uses it there: that call would
        have to load it again."""
        upstreams, running = upstreams_of(request), slot.call
        if running and running.session_id != session_id:
            other = await store_of(request).get_session(running.session_id)
            if other and other["model"] == model:
                where = await upstreams.resolve_server(other["model"], other["llm_server"])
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

    # -- OpenRouter --

    def key_state(backend: OpenRouterBackend, check: dict | None = None) -> dict:
        """What the page is told of the key: whether one is stored and its last
        characters, never the key; ``check`` when it was checked."""
        return {"set": backend.present, "hint": key_hint(backend.key), "check": check}

    async def checked(backend: OpenRouterBackend, key: Secret) -> dict:
        """What OpenRouter says of ``key`` (see ``OpenRouterBackend.key_status``),
        with ``checked`` false and the reason in ``error`` when it cannot be asked."""
        try:
            return {"checked": True, **await backend.key_status(key)}
        except UpstreamError as e:
            logger.warning(f"Checking the OpenRouter key failed: {e}")
            return {"checked": False, "valid": None, "error": explain_openrouter(e)}

    @app.get("/api/openrouter/catalogue")
    async def openrouter_catalogue(request: Request, refresh: bool = False) -> dict:
        """OpenRouter's models that can chat and write text, with what the catalogue
        view shows of each and whether it is saved. Read from OpenRouter when there
        is no copy, the copy is an hour old, or with ``?refresh=true``; it needs no
        key. A failed read keeps the old copy, marked ``stale`` with the reason in
        ``error``; without a copy it is a 502 with the reason."""
        backend = openrouter_of(request)
        try:
            catalogue = await backend.catalogue(fresh=refresh)
        except UpstreamError as e:
            raise HTTPException(status_code=502, detail=explain(e, OPENROUTER)) from None
        saved = set(await backend.list_models())
        return {
            "models": [
                {**info.describe(), "saved": info.id in saved} for info in catalogue.models.values()
            ],
            "fetched_at": catalogue.fetched,
            "stale": catalogue.stale,
            "error": catalogue.error,
        }

    @app.get("/api/openrouter/saved")
    async def saved_openrouter_models(request: Request) -> list[dict]:
        """The saved OpenRouter models, key or not, as ``/api/models`` lists them
        while a key is stored. Nothing is asked of OpenRouter."""
        return await openrouter_of(request).describe_models()

    @app.put("/api/openrouter/saved/{model:path}")
    async def save_openrouter_model(request: Request, model: str) -> dict:
        """Save a model of the catalogue for the model screen (the catalogue is read
        if there is no copy). Its details are kept, so the screen shows it without
        the catalogue. Saving one saved already brings its details up to date."""
        backend = openrouter_of(request)
        try:
            catalogue = await backend.catalogue()
        except UpstreamError as e:
            raise HTTPException(status_code=502, detail=explain(e, OPENROUTER)) from None
        info = catalogue.models.get(model)
        if info is None:
            raise HTTPException(
                status_code=404,
                detail=f"OpenRouter does not list the model “{model}” as one that can chat.",
            )
        added = await store_of(request).save_model({**info.row(), "offered": True})
        return {**info.describe(), "saved": True, "added": added}

    @app.delete("/api/openrouter/saved/{model:path}", status_code=204)
    async def remove_openrouter_model(request: Request, model: str) -> Response:
        """Take a model off the saved list. Sessions using it keep it."""
        if not await store_of(request).remove_model(model):
            raise HTTPException(status_code=404, detail=f"“{model}” is not saved.")
        return Response(status_code=204)

    @app.get("/api/openrouter/key")
    async def openrouter_key(request: Request, check: bool = False) -> dict:
        """Whether a key is stored, with its last four characters to tell it by; with
        ``?check=true`` also whether OpenRouter takes it and the credit it has left
        (one request to OpenRouter; only when a person asks)."""
        backend = openrouter_of(request)
        if not check or backend.key is None:
            return key_state(backend)
        return key_state(backend, await checked(backend, backend.key))

    @app.put("/api/openrouter/key")
    async def store_openrouter_key(request: Request, body: NewKey) -> dict:
        """Store a pasted key, replacing any other, once OpenRouter has taken it (one
        request). A key OpenRouter does not accept is not stored; one that cannot be
        checked (OpenRouter cannot be reached) is stored, and the answer says it was
        not checked. The ``openrouter`` server is there from now on."""
        try:
            key = clean_key(body.key)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from None
        backend = openrouter_of(request)
        check = await checked(backend, key)
        if check["checked"] and not check["valid"]:
            raise HTTPException(
                status_code=422,
                detail="OpenRouter does not accept this key, so it was not stored. Check "
                "that it was copied whole.",
            )
        key_file: KeyFile = request.app.state.key_file
        try:
            await asyncio.to_thread(key_file.store, key)
        except OSError as e:
            logger.error(f"Storing the OpenRouter key in {key_file.path} failed: {e.strerror}")
            raise HTTPException(
                status_code=500, detail=f"The key could not be stored: {e.strerror}."
            ) from None
        backend.set_key(key)
        logger.info(
            "An OpenRouter key was stored"
            + ("" if check["checked"] else "; OpenRouter could not be asked to check it")
        )
        if not check["checked"]:
            check["error"] = f"The key is stored, but it could not be checked: {check['error']}"
        return key_state(backend, check)

    @app.delete("/api/openrouter/key", status_code=204)
    async def remove_openrouter_key(request: Request) -> Response:
        """Remove the stored key: OpenRouter is not offered from now on, and a call
        on one of its models gets a message saying a key is needed."""
        key_file: KeyFile = request.app.state.key_file
        try:
            await asyncio.to_thread(key_file.remove)
        except OSError as e:
            logger.error(f"Removing the OpenRouter key {key_file.path} failed: {e.strerror}")
            raise HTTPException(
                status_code=500, detail=f"The key could not be removed: {e.strerror}."
            ) from None
        openrouter_of(request).set_key(None)
        logger.info("The OpenRouter key was removed")
        return Response(status_code=204)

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

    @app.post("/api/offer")
    async def offer(request: Request, body: Offer) -> dict[str, Any]:
        """Start a call on a session: the SDP answer to the page's offer.

        Only one call runs at a time; another offer gets 409 with the session the
        running call is on.
        """
        await existing_session(request, body.session_id)
        upstreams, store = upstreams_of(request), store_of(request)
        if body.replaces and slot.call and slot.call.pc_id == body.replaces:
            logger.info(f"Call {body.replaces} is replaced by a reconnecting client")
            await slot.call.end("replaced")
        call = ActiveCall(body.session_id)
        try:
            slot.take(call)
        except CallBusy as busy:
            raise HTTPException(status_code=409, detail=await busy_detail(store, busy)) from None

        async def start_call(connection: SmallWebRTCConnection) -> None:
            call.pc_id = connection.pc_id
            call.task = asyncio.create_task(bot.run(connection, upstreams, store, call))
            call.task.add_done_callback(finished)

        def finished(task: asyncio.Task) -> None:
            slot.release(call)
            if not task.cancelled() and task.exception():
                logger.opt(exception=task.exception()).error(f"Call {call.pc_id} failed")

        try:
            answer = await webrtc.handle_web_request(
                SmallWebRTCRequest(sdp=body.sdp, type=body.type), start_call
            )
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

    async def busy_detail(store: Storage, busy: CallBusy) -> dict:
        session_id = busy.call.session_id
        session = await store.get_session(session_id)
        title = (session or {}).get("title") or "an untitled session"
        return {
            "message": f"A call is already active on “{title}”. Hang up there first.",
            "session_id": session_id,
        }

    app.mount("/", PageFiles(directory=STATIC_DIR, html=True), name="static")
    return app
