"""The Pipecat voice pipeline, one per call."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    FilterEnableFrame,
    Frame,
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    LLMUpdateSettingsFrame,
    MetricsFrame,
    TranscriptionFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADParamsUpdateFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
    UserTurnMessageAddedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from pipecat.workers.runner import WorkerRunner

from voicedm.config import (
    CONTEXT_MAX,
    DEFAULT_VAD_LEVEL,
    DEFAULT_VAD_STOP_MS,
    PARAKEET,
    VAD_LEVELS,
    WHISPER,
    Config,
)
from voicedm.context import Resolved
from voicedm.context import resolve as resolve_context
from voicedm.memory import (
    CallMemory,
    Compaction,
    MemoryLLMService,
    OllamaServerFrame,
    build_context,
    chat_summariser,
    ollama_summariser,
)
from voicedm.naming import chat_end
from voicedm.noise import NoiseFilter
from voicedm.ollama_llm import Counted, Dropped, OllamaChatLLMService, Reasoned, ThinkOption
from voicedm.random_messages import BEFORE, Drawn, draw
from voicedm.replies import KeptPart, context_aggregators, continued, resume_point
from voicedm.silence import SilenceTimer, effective_silence_message
from voicedm.sound_tags import spoken_system_prompt
from voicedm.storage import PHOTO, RANDOM, SILENCE, Storage
from voicedm.storage import now as utc_now
from voicedm.stt import (
    PARAKEET_SIZES,
    SAMPLE_RATE,
    ParakeetLoader,
    ParakeetSTTService,
    SharedWhisperSTTService,
    load_whisper,
)
from voicedm.tools import tool_set
from voicedm.tts_chatterbox import ChatterboxTTSService
from voicedm.unheard import SpeechStopStrategy
from voicedm.upstream import CHATTERBOX, OLLAMA, UpstreamError, Upstreams, explain

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

    from voicedm.app import ActiveCall

IN_SAMPLE_RATE = SAMPLE_RATE  # what Silero and the speech recognisers read
OUT_SAMPLE_RATE = 24000  # what Chatterbox produces

# Seconds for the client to connect once it has the answer to its offer.
CONNECT_TIMEOUT = 30.0
# Seconds without any audio from the client after which its connection counts as gone.
# A browser sends audio packets continuously, muted or not.
SILENCE_TIMEOUT = 10.0
# Seconds for a last message to the page to go out before the server ends a call.
END_MESSAGE_GRACE = 0.3
# The session settings the system prompt of the replies is put together from (see
# ``spoken_system_prompt``).
PROMPT_FIELDS = ("system_prompt", "sound_tags", "sound_tag_prompt")
# The session settings the voice detection's settings are put together from (see
# ``vad_params``).
VAD_FIELDS = ("vad_stop_ms", "vad_level")


@dataclass
class _Turn:
    number: int
    speech_end: float | None = None  # the last time the VAD heard the user stop
    replying: bool = False  # the user's turn has ended and the reply is under way
    marks: dict[str, float] = field(default_factory=dict)  # event -> monotonic time
    ttfb: dict[str, float] = field(default_factory=dict)  # service -> seconds


class TurnTimingObserver(BaseObserver):
    """Logs one line per turn: where the time from the end of the user's speech to
    the bot's first audio went.

    Times are seconds after the end of the user's speech as the VAD reports it
    (which is itself the VAD's stop delay after the user fell silent):

    - ``transcript``: the transcript arrived; ``turn_end``: the user's turn was
      declared over and the reply started;
    - ``first_text``: the first text the LLM produced (for a model that reasons
      first, much later than its time to first byte);
    - ``first_audio``: the bot's first audio started playing (the headline number);
    - ``llm_end``: the LLM finished its reply;
    - ``ttfb_stt``, ``ttfb_llm``, ``ttfb_tts``: Pipecat's time-to-first-byte metric
      of each service for this turn (TTS: its first sentence).

    A turn ends when its reply has been played to the end, or when the user starts
    the next turn (``interrupted`` if a reply was under way then), or with the call.
    What the interrupted reply's services report after that is not counted again.
    """

    MARKS = ("transcript", "turn_end", "first_text", "first_audio", "llm_end")

    def __init__(
        self,
        services: dict[str, FrameProcessor],
        output: FrameProcessor,
        label: str = "",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self._clock = clock
        self._roles = {processor.name: role for role, processor in services.items()}
        self._output = output
        self._label = label
        self._count = 0
        self._turn: _Turn | None = None
        self.turns: list[dict] = []  # what was logged, for tests

    async def on_push_frame(self, data: FramePushed) -> None:
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        frame, now, turn = data.frame, self._clock(), self._turn
        # The reply's end, once the output transport has played everything before it.
        if isinstance(frame, LLMFullResponseEndFrame) and data.source is self._output:
            if turn and turn.replying:
                self._finish(interrupted=False)
            return
        # Broadcast frames travel both ways as two frames; count the downstream one,
        # where it is first pushed.
        if not data.first_push:
            return
        if isinstance(frame, UserStartedSpeakingFrame):
            # A reply still under way is interrupted; speech that ended no turn
            # (and got no reply) is not a turn to report.
            if turn and turn.replying:
                self._finish(interrupted=True)
            self._count += 1
            self._turn = _Turn(self._count)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            if turn and turn.replying:
                self._finish(interrupted=True)
        elif turn is None:
            return
        elif not turn.replying:
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                turn.speech_end = now
            elif isinstance(frame, TranscriptionFrame):
                turn.marks["transcript"] = now
            elif isinstance(frame, UserStoppedSpeakingFrame):
                turn.replying = True
                turn.marks["turn_end"] = now
            elif isinstance(frame, MetricsFrame):
                self._ttfb(turn, frame, ("stt",), latest=True)
        elif isinstance(frame, LLMTextFrame):
            turn.marks.setdefault("first_text", now)
        elif isinstance(frame, BotStartedSpeakingFrame):
            turn.marks.setdefault("first_audio", now)
        elif isinstance(frame, LLMFullResponseEndFrame):
            turn.marks.setdefault("llm_end", now)
        elif isinstance(frame, MetricsFrame):
            self._ttfb(turn, frame, ("llm", "tts"), latest=False)

    def _ttfb(self, turn: _Turn, frame: MetricsFrame, roles: tuple, latest: bool) -> None:
        for metric in frame.data:
            role = self._roles.get(metric.processor)
            fresh = latest or role not in turn.ttfb
            if isinstance(metric, TTFBMetricsData) and role in roles and fresh:
                turn.ttfb[role] = metric.value

    def _finish(self, interrupted: bool) -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        base = turn.speech_end

        def seconds(value: float | None) -> str:
            return "-" if value is None else f"{value:.2f}"

        values: dict[str, float | None] = {
            name: (turn.marks[name] - base if base and name in turn.marks else None)
            for name in self.MARKS
        }
        for role in ("stt", "llm", "tts"):
            values[f"ttfb_{role}"] = turn.ttfb.get(role)
        self.turns.append({"turn": turn.number, **values, "interrupted": interrupted})
        fields = " ".join(f"{name}={seconds(value)}" for name, value in values.items())
        logger.info(
            f"Turn timing{self._label}: turn={turn.number} {fields} "
            f"interrupted={'yes' if interrupted else 'no'}"
        )


class InputAudioWatch(BaseObserver):
    """Remembers when audio last arrived from the client.

    A browser sends audio packets all the time, even when muted (silence), so a
    long gap means the connection is gone, whether or not WebRTC has noticed.
    """

    def __init__(self) -> None:
        super().__init__()
        self.last = time.monotonic()

    async def on_push_frame(self, data: FramePushed) -> None:
        if isinstance(data.frame, InputAudioRawFrame):
            self.last = time.monotonic()


class TurnRecorder:
    """Saves each finished turn of a call as a message of the call's session.

    Hooks the context aggregators' turn events: the user aggregator reports the text
    it wrote to the context, the assistant aggregator the reply as far as it was
    spoken (it sits after the output transport, which releases text as its audio
    plays) and whether it was interrupted. Event handlers run as separate tasks, so
    a lock keeps the writes in the order the turns finished. ``after_reply`` is called
    once each reply has ended and been saved: between turns. ``on_saved`` is called
    after each message is saved, so the page can show the session's new title.

    ``add_user_turn`` puts a user message into the call that is not the user's words
    (a silence); those, spoken or typed, come as transcriptions. So does the
    description of a photo: ``expect`` names text that is on its way, and the user
    message that holds it is stored as of its kind, with that text shown as given (a
    photo in the built-in wording, whatever wording the model got: see
    ``photos._WRAPPED``). A random message that went with a user message (see
    ``random_messages``) is stored beside it, in the order the context has them, both
    or neither.

    After ``resume`` (a reply cut off by speech without words goes on), the next reply
    is the rest of the last one: it joins that stored message, which counts as
    interrupted only if the rest is interrupted too.

    Each message is shown with its whitespace tidied, and stored also with the text
    the call's context holds for it: the user's words as the user aggregator wrote
    them, a reply as the assistant aggregator kept it (``kept_text``, the whole
    message when it went on). The next call starts from that text (see
    ``memory.build_context``).

    A reply that called tools is stored as the messages the context holds of it
    (``_save_parts``): the model's answers with their calls, the results, and the
    words it ended with, in one transaction.
    """

    def __init__(
        self,
        store: Storage,
        session_id: int,
        llm_model: Callable[[], str],
        after_reply: Callable[[], None] | None = None,
        on_save_error: Callable[[], Awaitable[None]] | None = None,
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        self.store = store
        self.session_id = session_id
        self._llm_model = llm_model
        self._after_reply = after_reply
        self._on_save_error = on_save_error
        self._on_saved = on_saved
        self._reply_model: str | None = None
        self._lock = asyncio.Lock()
        self._user: LLMUserAggregator | None = None
        # The last message saved: (id, role, content).
        self._last: tuple[int, str, str] | None = None
        # The stored reply that the next one goes on with: (id, content).
        self._resuming: tuple[int, str] | None = None
        # Text on its way into the call as a user turn of another kind:
        # (text, kind, text shown for it), each with its whitespace tidied.
        self._expected: list[tuple[str, str, str]] = []

    def attach(self, aggregators: LLMContextAggregatorPair) -> None:
        user, assistant = aggregators.user(), aggregators.assistant()
        self._user = user

        @user.event_handler("on_user_turn_message_added")
        async def on_user_turn(aggregator, message: UserTurnMessageAddedMessage) -> None:
            # What went with the message, taken before anything is awaited.
            drawn = aggregator.drawn_with()
            content, kind = self._shown_of(message.content)
            if drawn:
                await self._save_with(drawn, content, kind, message.content)
            else:
                await self._save("user", content, kind=kind, context=message.content)

        @assistant.event_handler("on_assistant_turn_started")
        async def on_assistant_started(aggregator) -> None:
            # A model change mid-reply applies from the next turn; remember this one's.
            self._reply_model = self._llm_model()

        @assistant.event_handler("on_assistant_turn_stopped")
        async def on_assistant_turn(aggregator, message: AssistantTurnStoppedMessage) -> None:
            model = self._reply_model or self._llm_model()
            # The whole reply as the context holds it, taken before anything is awaited.
            context = getattr(aggregator, "kept_text", "") or message.content
            parts = getattr(aggregator, "kept_parts", None)
            resuming, self._resuming = self._resuming, None
            if parts:
                await self._save_parts(parts, model, resuming)
            elif resuming:
                await self._save_rest(resuming, message.content, message.interrupted, context)
            else:
                await self._save(
                    "assistant", message.content, model, message.interrupted, context=context
                )
            if self._after_reply:
                self._after_reply()

    def expect(self, text: str, kind: str, shown: str | None = None) -> None:
        """``text`` is on its way as (part of) a user turn: the message it ends up in
        is of ``kind``, and shows ``shown`` (by default ``text``) where it is. The
        context keeps ``text``."""
        text = " ".join(text.split())
        self._expected.append((text, kind, text if shown is None else " ".join(shown.split())))

    def _shown_of(self, content: str) -> tuple[str, str | None]:
        """A user message as it is shown and stored, with the text expected in it
        shown as given (taken off the list), and its kind: that of the first expected
        text in it, else none."""
        content = " ".join(content.split())
        found = [entry for entry in self._expected if entry[0] in content]
        for entry in found:
            self._expected.remove(entry)
            text, _, shown = entry
            content = content.replace(text, shown, 1)
        return content, (found[0][1] if found else None)

    def own_words(self, content: str) -> bool:
        """Whether a user message has words of the user's own, spoken or typed: more
        than the text expected in it (a photo's description)."""
        content = " ".join(content.split())
        for text, _, _ in self._expected:
            content = content.replace(text, "", 1)
        return bool(content.strip())

    async def resume(self) -> None:
        """The next reply goes on with the last one, if that was a reply: it was cut
        off before it ended. Otherwise none of it was spoken, and the next reply is
        all of it."""
        async with self._lock:
            last = self._last
            self._resuming = (last[0], last[2]) if last and last[1] == "assistant" else None

    async def add_user_turn(self, text: str, kind: str | None = None) -> None:
        """A user message that is no user turn: ``text`` joins the call's context,
        is stored (as a message of ``kind``) and gets a reply as speech does, without
        interrupting anything or counting as the user speaking.

        The context frame comes from the user aggregator, as a spoken turn's does, so
        everything that watches for a turn sees this one too. The message is in the
        context before anything is awaited, so no turn can come in between.
        """
        if self._user is None:
            raise RuntimeError("TurnRecorder.attach() has not run")
        self._user.add_messages([{"role": "user", "content": text}])
        await self._save("user", text, kind=kind)
        await self._user.push_context_frame()

    async def _save(
        self,
        role: str,
        content: str,
        model: str | None = None,
        interrupted: bool = False,
        kind: str | None = None,
        context: str | None = None,
    ) -> None:
        # The context holds ``context`` (by default the text as it came); the
        # aggregators join transcript segments and sentences with runs of spaces.
        context = content if context is None else context
        content = " ".join(content.split())
        async with self._lock:
            # A reply interrupted before any of it was spoken leaves nothing to keep.
            if not content:
                return
            try:
                saved = await self.store.add_message(
                    self.session_id,
                    role,
                    content,
                    model=model,
                    interrupted=interrupted,
                    kind=kind,
                    context_text=context,
                )
            except Exception:
                # The call goes on; the page is told the history has a gap.
                logger.exception(f"Session {self.session_id}: could not save a {role} message")
                if self._on_save_error:
                    await self._on_save_error()
                return
            self._last = (saved["id"], role, content)
            if self._on_saved:
                self._on_saved()

    async def _save_with(self, drawn: Drawn, content: str, kind: str | None, context: str) -> None:
        """Store a user message and the random message that went with it, in one go,
        in the order the model got them."""
        words = {"role": "user", "content": content, "kind": kind, "context_text": context}
        extra = {
            "role": "user",
            "content": drawn.text,
            "kind": RANDOM,
            "random_group": drawn.group,
        }
        rows = [extra, words] if drawn.placement == BEFORE else [words, extra]
        async with self._lock:
            try:
                saved = await self.store.add_messages(self.session_id, rows)
            except Exception:
                logger.exception(f"Session {self.session_id}: could not save a user message")
                if self._on_save_error:
                    await self._on_save_error()
                return
            last = saved[-1]
            self._last = (last["id"], last["role"], last["content"])
            if self._on_saved:
                self._on_saved()

    async def _save_parts(
        self, parts: list[KeptPart], model: str, resuming: tuple[int, str] | None
    ) -> None:
        """Store a reply that called tools (``WrittenReplyAggregator.kept_parts``) in
        one go: each answer of the model with its calls (also one without words), each
        result, and the words it ended with. A first round that joined the reply it
        went on with changes that stored message instead."""
        rows: list[dict[str, Any]] = []
        update: dict[str, Any] | None = None
        for part in parts:
            message = part.message
            if message["role"] == "tool":
                rows.append({"role": "tool", "content": message["content"], "tool": part.meta})
                continue
            text = message["content"]
            row = {
                "role": "assistant",
                "content": " ".join(text.split()),
                "model": model,
                "interrupted": part.cut,
                "context_text": text,
                "tool_calls": message.get("tool_calls"),
            }
            if part.joined and resuming:
                update = {**row, "id": resuming[0]}
            else:
                rows.append(row)
        async with self._lock:
            try:
                saved = await self.store.add_messages(self.session_id, rows, update=update)
            except Exception:
                logger.exception(f"Session {self.session_id}: could not save a reply with tools")
                if self._on_save_error:
                    await self._on_save_error()
                return
            if saved:
                last = saved[-1]
                self._last = (last["id"], last["role"], last["content"])
            elif update is not None:
                self._last = (update["id"], "assistant", update["content"])
            if self._on_saved:
                self._on_saved()

    async def _save_rest(
        self, resuming: tuple[int, str], rest: str, interrupted: bool, context: str | None = None
    ) -> None:
        """Join the rest of a cut-off reply to the stored message (or put it in its
        place, if the model started the reply over); ``context`` is the whole message
        as the context now holds it."""
        rest = " ".join(rest.split())
        # Cut off again before any of it was spoken: the message stays as it was.
        if not rest:
            return
        message_id, before = resuming
        content = " ".join(continued(resume_point(before) + " ", rest).split())
        async with self._lock:
            try:
                await self.store.update_message(
                    message_id, content, interrupted=interrupted, context_text=context
                )
            except Exception:
                logger.exception(f"Session {self.session_id}: could not save a reply's rest")
                if self._on_save_error:
                    await self._on_save_error()
                return
            self._last = (message_id, "assistant", content)
            if self._on_saved:
                self._on_saved()


class UserTextInput(FrameProcessor):
    """Puts text into a call as the user's words, as if spoken and recognised.

    It sits between the speech recogniser and the user aggregator and passes every
    frame on. ``send(text)`` hands the aggregator a transcription of ``text``, so the
    turn takes the path a recognised utterance takes: it starts a user turn, which
    interrupts a reply under way; the turn ends once no more words come for the
    usual pause, and its text goes to the model, the session's history (and so the
    summary) and the page's transcript. Text sent while the user is speaking joins
    that turn, which ends when they stop. It is queued after the recogniser, which
    would otherwise count it in its own timing and mark it as the end of an
    utterance. An interruption must not drop it: the one its own turn starts would,
    for a second message sent right after the first.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def send(self, text: str) -> None:
        frame = TranscriptionFrame(text, "", time_now_iso8601())
        frame.interruptible = False
        await self.queue_frame(frame)


def vad_params(
    vad_stop_ms: int = DEFAULT_VAD_STOP_MS, vad_level: str = DEFAULT_VAD_LEVEL
) -> VADParams:
    """Voice detection settings for a session: its pause (milliseconds of silence that
    end a piece of speech) and its level (``VAD_LEVELS``: Silero's confidence, the
    least loudness and the time a sound must last to count as speech). The "normal"
    level is Pipecat's defaults.

    A ``VADParamsUpdateFrame`` replaces all of the analyzer's settings, so the call
    start and a change mid-call both build them here, from both settings.
    """
    return VADParams(stop_secs=vad_stop_ms / 1000, **VAD_LEVELS[vad_level])


def user_aggregator_params(
    vad_stop_ms: int, vad_level: str = DEFAULT_VAD_LEVEL
) -> LLMUserAggregatorParams:
    """The user aggregator's settings: voice detection with the session's pause, and
    a silence-based end of turn (the default smart-turn model needs torch), which
    also ends a turn that gave no words (see ``unheard``)."""
    return LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=vad_params(vad_stop_ms, vad_level)),
        user_turn_strategies=UserTurnStrategies(stop=[SpeechStopStrategy()]),
    )


def settings_frames(changes: dict[str, Any]) -> list[Frame]:
    """Update-settings frames for changed session settings, to queue into a running call.

    The LLM and TTS services apply them when the frames reach them, between turns.
    ``ollama_server`` (the Ollama server a newly picked model is on) goes ahead of the
    model, so no request pairs the new model with the old server. A new speech pause
    or detection level goes to the user aggregator's voice detection, with the other
    of the two (the call sends both when one changes), which applies them as the frame
    passes, so from the next piece of speech on. Noise suppression is switched in the
    input transport, on the next chunk of audio. The system instruction is put
    together from the system prompt and the sound tag settings that come with it (the
    call sends all of them when one changes). A new Chatterbox server
    (``chatterbox_url``, with ``chatterbox_service``: how messages name it) goes to the
    TTS service with the voice in one update, so no sentence pairs the new server with
    the old voice.
    """
    frames: list[Frame] = []
    if changes.keys() & set(VAD_FIELDS):
        vad = {name: changes[name] for name in VAD_FIELDS if name in changes}
        frames.append(VADParamsUpdateFrame(params=vad_params(**vad)))
    if "noise_filter" in changes:
        frames.append(FilterEnableFrame(enable=changes["noise_filter"]))
    if changes.get("ollama_server"):
        frames.append(OllamaServerFrame(server=changes["ollama_server"]))
    llm: dict[str, Any] = {}
    if "model" in changes:
        llm["model"] = changes["model"]
    if "system_prompt" in changes:
        llm["system_instruction"] = spoken_system_prompt(
            **{name: changes[name] for name in PROMPT_FIELDS if name in changes}
        )
    if "context_size" in changes:
        llm["context_size"] = changes["context_size"]
    if "keep_alive" in changes:
        llm["keep_alive"] = changes["keep_alive"]
    if "reasoning" in changes:
        llm["reasoning"] = changes["reasoning"]
    if llm:
        frames.append(LLMUpdateSettingsFrame(delta=OllamaChatLLMService.Settings(**llm)))
    tts: dict[str, Any] = {}
    if "voice" in changes:
        tts["voice"] = changes["voice"]
    if "chatterbox_url" in changes:
        tts["base_url"] = changes["chatterbox_url"]
        tts["service"] = changes["chatterbox_service"]
    if tts:
        frames.append(TTSUpdateSettingsFrame(delta=ChatterboxTTSService.Settings(**tts)))
    return frames


def explain_llm_error(error: ErrorFrame, model: str, service: str = OLLAMA) -> str:
    """A message for the page about a failed LLM request to ``service`` (how the
    Ollama server is named in messages)."""
    if isinstance(error.exception, UpstreamError):
        return explain(error.exception, service, model)
    return f"The language model failed: {error.error}"


# Sentences in a row that the TTS service failed to speak before a call is ended.
MAX_TTS_FAILURES = 3


def tts_gave_up(service: str = CHATTERBOX) -> str:
    """Why a call whose speech stopped working was ended, naming the voice server."""
    return f"Speech has stopped working, so the call was ended. Check {service} and call again."


TTS_GAVE_UP = tts_gave_up()


class ErrorReporter:
    """Turns the error frames that reach the pipeline worker into messages for the
    page: ``report(service, message)``.

    Speech that has stopped working ends the call (``give_up(message)``) rather than
    leaving a bot that answers in silence: after ``MAX_TTS_FAILURES`` sentences in a
    row failed, or once Pipecat has written the TTS service off for the rest of the
    call (it adds its own error for each reply that got no audio, and does that after
    a few in a row).
    """

    def __init__(
        self,
        llm: OllamaChatLLMService,
        tts: ChatterboxTTSService,
        report: Callable[[str, str], None],
        give_up: Callable[[str], None],
        llm_service: Callable[[], str] = lambda: OLLAMA,
    ) -> None:
        self.llm = llm
        self.tts = tts
        self.report = report
        self.give_up = give_up
        self.llm_service = llm_service  # names the call's Ollama server in messages
        self._gave_up = False

    def handle(self, frame: ErrorFrame) -> None:
        if frame.processor is self.tts:
            if "completed with no audio" not in frame.error:
                self.report("tts", frame.error)  # already a message for the page
            failing = self.tts.failures_in_a_row >= MAX_TTS_FAILURES
            if (failing or not self.tts.is_usable) and not self._gave_up:
                self._gave_up = True
                self.give_up(tts_gave_up(self.tts.settings.service))
        elif frame.processor is self.llm:
            model = self.llm.settings.model
            self.report("llm", explain_llm_error(frame, model, self.llm_service()))
        else:
            self.report("other", f"Something went wrong: {frame.error}")


class Bot:
    """Holds the models shared by all calls and runs one pipeline per call.

    Whisper is loaded at start; Parakeet (when the server offers it) on the first
    call that uses it, and then kept for the next ones. ``rng`` rolls the random
    messages (see ``random_messages``).
    """

    def __init__(self, config: Config, rng: random.Random | None = None) -> None:
        self.config = config
        self.rng = rng or random.Random()
        self.whisper: WhisperModel | None = None
        self.parakeet = ParakeetLoader(config) if PARAKEET in config.stt_engines else None
        # The ``think`` values left out for a model, learnt in earlier calls (see
        # ``ThinkOption``); kept until the server stops.
        self.think_dropped: Dropped = {}
        # The models (server, name) seen reasoning in calls; kept until the server
        # stops. The model list marks them as reasoning.
        self.reasoned: Reasoned = set()

    async def load(self) -> None:
        """Load Whisper once, at startup."""
        self.whisper = await asyncio.to_thread(load_whisper, self.config)

    async def run(
        self,
        connection: SmallWebRTCConnection,
        upstreams: Upstreams,
        store: Storage,
        call: ActiveCall,
    ) -> None:
        """Run the pipeline for one call on ``call.session_id`` until the call ends.

        A call ends when the client hangs up or its connection is gone, when the
        server ends it (``call.end``: shutdown, a replacing call, speech that has
        stopped working), or when the client never connects. The connection is
        closed however it ends, also if setting the pipeline up fails. The chat the
        call ended with goes to ``call.chat_ended``, for naming the session.
        """
        tasks: set[asyncio.Task] = set()
        memory: CallMemory | None = None
        try:
            worker, memory = await self._prepare(connection, upstreams, store, call, tasks)
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await runner.run()
        finally:
            call.detach()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if memory:
                await memory.close()
                await self._chat_ended(call, memory)
            await connection.disconnect()
            logger.info(f"Call {connection.pc_id} ended")

    @staticmethod
    async def _chat_ended(call: ActiveCall, memory: CallMemory) -> None:
        """Hand on the chat the call ended with; a failure only costs the name."""
        try:
            call.chat_ended(await chat_end(call.session_id, memory.llm, memory.context))
        except Exception:
            logger.exception(f"Session {call.session_id}: cannot hand on the chat for naming")

    async def _prepare(
        self,
        connection: SmallWebRTCConnection,
        upstreams: Upstreams,
        store: Storage,
        call: ActiveCall,
        tasks: set[asyncio.Task],
    ) -> tuple[PipelineWorker, CallMemory]:
        """Build the call's pipeline and hook up its events; ``tasks`` collects the
        background tasks to cancel when the call ends."""
        if self.whisper is None:
            raise RuntimeError("Bot.load() has not run")
        config = self.config
        pc_id = connection.pc_id
        session = await store.get_session(call.session_id)
        if session is None:
            raise RuntimeError(f"session {call.session_id} does not exist")
        history = await store.messages(call.session_id)
        model, voice = session["model"], session["voice"]
        # The Ollama server the call's requests go to; a model picked mid-call on
        # another server moves it.
        server = await upstreams.resolve_server(model, session["ollama_server"])
        # The Chatterbox server the call speaks with (the first one when the session
        # has none, or one no longer configured); another picked mid-call moves it.
        voice_server = upstreams.voice_server(session["chatterbox_server"])
        # The session's context size choice: a number of tokens, or Max (the model's
        # own largest context, ``CONTEXT_MAX``).
        context_choice = session["context_size"]
        # What each choice came to for a model on a server in this call. Max is
        # resolved once per model and server, so the number stays the same for the
        # whole call (including when the server cannot be asked again later on).
        resolved: dict[tuple[str | None, str, int], Resolved] = {}

        async def resolved_size() -> Resolved:
            key = (server, model, context_choice)
            if key not in resolved:
                resolved[key] = await resolve_context(upstreams, context_choice, model, server)
            return resolved[key]

        # What every request to Ollama asks the model to be loaded with, in tokens: a
        # request with another size would make Ollama reload it. The replies, the
        # warm-up, the summaries, the photos of the call's own model and the title
        # after the call all send this one.
        first = await resolved_size()
        context_size = first.tokens
        call.context_tokens = context_size
        # How long Ollama keeps the model loaded after each request; every request
        # sends it, as one without it would keep whatever time the last one set.
        keep_alive = session["keep_alive"]
        # The voice detection's settings, kept whole: a change to one sends both.
        vad = {name: session[name] for name in VAD_FIELDS}
        silence_timeout = session["silence_timeout"]
        # The text the model gets for a silence; a change is sent the next time the
        # timer fires.
        silence_message = effective_silence_message(session["silence_message"])
        # Whether the model is asked to reason (Ollama's ``think``); a change applies
        # from the next reply, and never reloads the model.
        reasoning = session["reasoning"]
        # What the system prompt of the replies is made of: the session's prompt and,
        # when the model is asked for sound tags, the instruction for them. Kept whole,
        # so a change to one of them puts it together again.
        prompt = {name: session[name] for name in PROMPT_FIELDS}
        # The speech recogniser is the session's at the start of the call; a change
        # applies from the next call. One the server does not offer (any more) gives
        # way to Whisper.
        engine, engine_note = session["stt_engine"], None
        if engine == PARAKEET and self.parakeet is None:
            engine = WHISPER
            engine_note = (
                "Parakeet speech recognition is not available on this server, so this "
                "call uses Whisper."
            )
        # Noise taken out of the caller's audio before speech detection and recognition
        # hear it, if the session asks for it; a change during the call switches it.
        # None where the server has no RNNoise: the page shows the setting as
        # unavailable then.
        noise_filter = NoiseFilter(session["noise_filter"]) if config.noise_filter else None
        noise = "unavailable" if noise_filter is None else "on" if noise_filter.enabled else "off"
        context = LLMContext(messages=build_context(session, history))
        logger.info(
            f"Call {pc_id} on session {call.session_id}: model {model} on {server}, context "
            f"{context_size}{' (max)' if context_choice == CONTEXT_MAX else ''}, kept loaded "
            f"{keep_alive}s, reasoning {reasoning}, voice "
            f"{voice} on {voice_server}, speech pause {vad['vad_stop_ms']} ms, speech "
            f"detection {vad['vad_level']}, speech recognition {engine}, noise "
            f"suppression {noise}, silence timer "
            f"{f'{silence_timeout}s' if silence_timeout else 'off'}, sound tags "
            f"{'on' if prompt['sound_tags'] else 'off'}, {len(history)} earlier "
            f"messages, {len(context.messages)} of them after the summary "
            f"({len(session['summary'])} characters)"
        )

        def background(coro: Coroutine) -> asyncio.Task:
            task = asyncio.create_task(coro)
            tasks.add(task)
            task.add_done_callback(tasks.discard)
            return task

        def send(data: dict) -> None:
            """A server message to the page, straight onto the data channel (queued
            until it opens), so it is not held up behind the pipeline's frames."""
            message = {"label": "rtvi-ai", "type": "server-message", "data": data}
            connection.send_app_message(message)

        def report(service: str, message: str) -> None:
            send({"type": "error", "service": service, "message": message})

        transport = SmallWebRTCTransport(
            webrtc_connection=connection,
            params=TransportParams(
                audio_in_enabled=True, audio_out_enabled=True, audio_in_filter=noise_filter
            ),
        )

        def stt_fell_back(message: str) -> None:
            send({"type": "notice", "key": "stt", "message": message})

        def think_left_out(message: str) -> None:
            send({"type": "notice", "key": "think", "message": message})

        def tools_left_out(message: str) -> None:
            send({"type": "notice", "key": "tools", "message": message})

        # The counts are stored in the order they came, those of a reply's rounds too.
        counting = asyncio.Lock()

        def keep_usage(counted: Counted) -> Coroutine:
            """Store how much of the context the reply took, and tell the page. What is
            true of the request now is read at once, the rest runs in the background,
            so the reply does not wait for it."""
            usage = {**asdict(counted), "summary_upto": llm.summary_upto, "at": utc_now()}

            async def keep() -> None:
                async with counting:
                    try:
                        await store.set_context_usage(call.session_id, usage)
                    except Exception:
                        logger.exception(f"Call {pc_id}: cannot store the context usage")
                    send({"type": "context-usage", "usage": usage})

            return keep()

        # What did not work of the reasoning setting for a model, shared by the
        # replies and the summaries and with later calls, so none sends it again.
        think = ThinkOption(
            notify=think_left_out, dropped=self.think_dropped, reasoned=self.reasoned
        )

        stt: SharedWhisperSTTService | ParakeetSTTService
        if engine == PARAKEET and self.parakeet is not None:
            stt = ParakeetSTTService(
                loader=self.parakeet, fallback=self.whisper, on_fallback=stt_fell_back
            )
        else:
            stt = SharedWhisperSTTService(
                whisper=self.whisper,
                settings=WhisperSTTService.Settings(
                    model=config.whisper_model, language=Language.EN
                ),
            )
        # The system instruction is the session's system prompt (with the instruction for
        # sound tags when they are asked for) plus its summary.
        llm = MemoryLLMService(
            summary=session["summary"],
            summary_upto=session["summary_upto"],
            upstreams=upstreams,
            server=server,
            settings=MemoryLLMService.Settings(
                model=model,
                system_instruction=spoken_system_prompt(**prompt),
                context_size=context_size,
                keep_alive=keep_alive,
                reasoning=reasoning,
            ),
            think=think,
            # The tools that are on, read at the start of each reply, so a change in
            # the page applies from the next one; none where the server has them off.
            tools=(lambda: tool_set(store)) if config.tools else None,
            on_tools_left_out=tools_left_out,
            on_counted=lambda counted: background(keep_usage(counted)),
        )
        tts = ChatterboxTTSService(
            base_url=upstreams.chatterbox_url(voice_server),
            service=upstreams.voice_service(voice_server),
            voice=voice,
            client=upstreams.client,
            timeout=config.tts_timeout,
            expressions=session["expressions"],
            sound_tags=session["sound_tags"],
        )

        async def on_unheard(resume: bool) -> None:
            """Speech without words ended a turn: the model is asked nothing, and a
            reply it cut off goes on (``resume``). The page shows no user message."""
            if resume:
                await recorder.resume()
            send({"type": "unheard", "resume": resume})

        async def draw_for(text: str) -> Drawn | None:
            """The random message to go with a message of the user, if any: only with
            words of their own, not with a photo alone."""
            return await draw(store, self.rng) if recorder.own_words(text) else None

        def on_drawn(drawn: Drawn) -> None:
            """The page shows it beside the user's words."""
            logger.info(
                f"Call {pc_id}: a random message of {len(drawn.text)} characters goes "
                f"{drawn.placement} the user's"
            )
            send(
                {
                    "type": "random-message",
                    "text": drawn.text,
                    "group": drawn.group,
                    "placement": drawn.placement,
                }
            )

        # The context keeps each reply as the model wrote it, so Ollama's cache holds,
        # and as far as the client heard it.
        aggregators = context_aggregators(
            context,
            written=lambda: llm.written,
            rounds=lambda: llm.rounds,
            connected=connection.is_connected,
            user_params=user_aggregator_params(**vad),
            on_unheard=on_unheard,
            draw=draw_for,
            on_drawn=on_drawn,
        )
        # Summarises with the call's current model, server, context size and keep-alive
        # time, as the session has them, so no second model gets loaded and none is
        # reloaded; asked not to reason when the session's reasoning is off.
        summarise = ollama_summariser(
            upstreams,
            lambda: model,
            config.summary_prompt,
            config.summary_timeout,
            lambda: server,
            lambda: context_size,
            lambda: keep_alive,
            lambda: reasoning,
            think,
        )
        # How the session compacts (separately or in the chat, how many messages
        # stay, the instruction in the chat); a change applies from the next fold.
        compaction = Compaction.of(session)

        def memory_news(message: dict) -> None:
            send(message)
            # No silence is counted while a summary is written: a reply would wait.
            if message["state"] == "started":
                silence.hold(True)
            elif message["state"] in ("done", "failed"):
                silence.hold(False)

        # The budget follows the context window and the system instruction; the page
        # is told when a fold starts, ends and is switched in.
        memory = CallMemory(
            store,
            session,
            context,
            llm,
            summarise,
            notify=memory_news,
            in_chat=chat_summariser(llm, config.summary_timeout),
            compaction=lambda: compaction,
            service=lambda: upstreams.service(llm.server),
        )

        @llm.event_handler("on_context_changed")
        async def on_context_changed(llm) -> None:
            memory.request_fold()

        async def save_failed() -> None:
            report(
                "storage",
                "Could not save the conversation; the call goes on, but the history "
                "may miss what was just said.",
            )

        recorder = TurnRecorder(
            store,
            call.session_id,
            lambda: llm.settings.model,
            after_reply=memory.request_fold,
            on_save_error=save_failed,
            # The page reloads the session list then: the title is the last message.
            on_saved=lambda: send({"type": "saved"}),
        )
        recorder.attach(aggregators)

        async def on_silence(message: str) -> None:
            """Tell the model the user said nothing, with the session's text for it.
            Not as a typed message is put in: that starts a user turn, which would
            interrupt, count as the user saying something and be stored as their
            words."""
            send({"type": "silence"})  # the page shows a marker in the transcript
            silence.reply_requested()
            await recorder.add_user_turn(message, SILENCE)

        output = transport.output()
        typed = UserTextInput()
        silence = SilenceTimer(
            silence_timeout,
            on_silence,
            message=silence_message,
            user=aggregators.user(),
            output=output,
            spawn=background,
        )

        # Words from the user, spoken or typed (which go in as a transcription).
        @aggregators.user().event_handler("on_user_turn_message_added")
        async def on_user_message(aggregator, message: UserTurnMessageAddedMessage) -> None:
            silence.user_spoke()

        pipeline = Pipeline(
            [
                transport.input(),
                stt,
                typed,
                aggregators.user(),
                llm,
                tts,
                output,
                aggregators.assistant(),
            ]
        )
        audio_in = InputAudioWatch()
        timing = TurnTimingObserver(
            {"stt": stt, "llm": llm, "tts": tts}, output, label=f" (session {call.session_id})"
        )
        # RTVI is added by the worker by default: transcripts and bot state go to the
        # page over the data channel. It also forwards error frames as raw RTVI
        # "error" messages; the page shows the server's own messages instead.
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=IN_SAMPLE_RATE,
                audio_out_sample_rate=OUT_SAMPLE_RATE,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            observers=[timing, audio_in, silence],
            # A call ends when the client hangs up, not after a quiet spell.
            idle_timeout_secs=None,
        )
        ending = False

        async def end_call(reason: str, message: str | None = None, retry: bool = False) -> None:
            """End the call from the server side, telling the page why first."""
            nonlocal ending
            if ending:
                return
            ending = True
            logger.info(f"Call {pc_id}: ending ({reason})")
            send({"type": "call-ended", "reason": reason, "message": message, "retry": retry})
            await asyncio.sleep(END_MESSAGE_GRACE)  # let the message go out first
            await worker.cancel(reason=reason)

        # A change may wait for the model's largest context to be asked; the next
        # waits for it, so none is resolved for a model another change has left.
        changing = asyncio.Lock()

        async def update_settings(changes: dict[str, Any]) -> None:
            async with changing:
                await change_settings(changes)

        async def change_settings(changes: dict[str, Any]) -> None:
            nonlocal server, model, context_size, context_choice, keep_alive, reasoning
            nonlocal voice, voice_server
            logger.info(f"Call {pc_id}: settings changed: {sorted(changes)}")
            moved = changes.get("ollama_server") or server
            if moved != server:
                server = moved
                logger.info(f"Call {pc_id}: the model is now on {server}")
            voice = changes.get("voice", voice)
            speaks_with = changes.get("chatterbox_server") or voice_server
            if speaks_with != voice_server:
                voice_server = speaks_with
                logger.info(f"Call {pc_id}: the voice is now on {voice_server}")
                # From the next sentence the TTS service speaks there: the one being
                # spoken, and those of the reply before the change, are not cut.
                changes = {
                    **changes,
                    "voice": voice,
                    "chatterbox_url": upstreams.chatterbox_url(voice_server),
                    "chatterbox_service": upstreams.voice_service(voice_server),
                }
                # Start the new server now (it may be stopped), and tell the page at
                # once if it cannot be reached.
                background(warm_up({"chatterbox": voice}))
            model = changes.get("model", model)
            # The choice goes on as tokens, and only when the number changes: with Max,
            # another model or server can give another number, or the same one.
            if changes.keys() & {"model", "ollama_server", "context_size"}:
                context_choice = changes.get("context_size", context_choice)
                changes = {name: value for name, value in changes.items() if name != "context_size"}
                size = await resolved_size()
                tell_fallback(size)
                if size.tokens != context_size:
                    context_size = size.tokens
                    call.context_tokens = context_size
                    changes["context_size"] = context_size
            keep_alive = changes.get("keep_alive", keep_alive)
            reasoning = changes.get("reasoning", reasoning)
            if changes.keys() & prompt.keys():
                prompt.update((name, changes[name]) for name in PROMPT_FIELDS if name in changes)
                changes = {**changes, **prompt}
            if changes.keys() & vad.keys():
                vad.update((name, changes[name]) for name in VAD_FIELDS if name in changes)
                changes = {**changes, **vad}
            if "expressions" in changes:
                tts.expressions = changes["expressions"]
            if "sound_tags" in changes:
                tts.sound_tags = changes["sound_tags"]
            if "silence_timeout" in changes:
                silence.set_seconds(changes["silence_timeout"])
            if "silence_message" in changes:
                silence.message = effective_silence_message(changes["silence_message"])
            compaction.update(changes)
            if noise_filter is None:
                changes = {name: value for name, value in changes.items() if name != "noise_filter"}
            frames = settings_frames(changes)
            if frames:
                await worker.queue_frames(frames)
            if "model" in changes:
                # Pipecat writes the LLM service off after an error such as a missing
                # model; a new model is a fresh start.
                await llm.set_usable(True)
            if "model" in changes or "context_size" in changes:
                # Load the model (again, with the new size) now rather than on the
                # next turn.
                background(warm_up({"ollama": model}))

        def tell_fallback(size: Resolved) -> None:
            """Tell the page when Max uses the fallback, as the model's largest context
            could not be found; withdrawn once the call uses a number that was."""
            if size.problem:
                logger.warning(f"Call {pc_id}: {size.problem}")
            send({"type": "notice", "key": "context-max", "message": size.problem})

        async def warm_up(targets: dict[str, str]) -> None:
            """Warm the upstreams in ``targets`` (name -> model or voice), telling the
            page which are still pending and, at the end, which failed and why."""
            pending = set(targets)
            errors: dict[str, str] = {}
            send({"type": "warmup", "state": "warming", "pending": sorted(pending)})
            started = time.monotonic()

            async def one(name: str, what: str) -> None:
                if name == "ollama":
                    error = await warm_up_model(what)
                elif name.startswith("stt"):
                    # Never an error: a model that cannot be loaded gives way to
                    # Whisper, and the page gets a notice of its own.
                    await stt.prepare()
                    error = None
                else:
                    error = await upstreams.warm_up_voice(what, voice_server)
                pending.discard(name)
                if error:
                    errors[name] = error
                if pending:
                    send({"type": "warmup", "state": "warming", "pending": sorted(pending)})

            await asyncio.gather(*(one(name, what) for name, what in targets.items()))
            result = {name: name not in errors for name in targets}
            logger.info(f"Warm-up finished in {time.monotonic() - started:.1f}s: {result}")
            send({"type": "warmup", "state": "done", **result, "errors": errors})

        async def warm_up_model(name: str) -> str | None:
            """Load the model with the call's context size, then see what size it got."""
            where, size = server, context_size
            error = await upstreams.warm_up_model(
                name, where, context_size=size, keep_alive=keep_alive
            )
            if error is None:
                await check_loaded_context(name, where, size)
            return error

        async def check_loaded_context(name: str, where: str, size: int) -> None:
            """Ollama gives a model no more context than it was made for. The memory
            budget then follows the size the model really got, and the page says so."""
            loaded = await upstreams.loaded_context(name, where)
            if loaded is None:
                return
            llm.note_loaded_context(name, size, loaded)
            message = None
            if loaded < size:
                logger.warning(
                    f"Call {pc_id}: {name} was loaded with {loaded} tokens of context, "
                    f"not the {size} asked for; the memory budget follows {loaded}"
                )
                message = (
                    f"The model “{name}” holds at most {loaded} tokens of context, so "
                    "the conversation is kept within that."
                )
                memory.request_fold()
            send({"type": "notice", "key": "context", "message": message})

        async def type_text(text: str, kind: str | None = None, shown: str | None = None) -> None:
            what = "a photo's description" if kind == PHOTO else "a typed message"
            logger.info(f"Call {pc_id}: {what} of {len(text)} characters")
            if kind:
                recorder.expect(text, kind, shown)
            if shown is not None:
                # Before the text's transcription, which comes through the pipeline:
                # the page shows ``shown`` where it finds ``text``.
                send({"type": "shown-as", "text": text, "shown": shown})
            await typed.send(text)

        def describing(on: bool) -> None:
            silence.describing(on)
            # The photo model may be the chat model: its request takes the cache from
            # the chat until the reply to the description (see naming).
            if on:
                llm.chat_cached = None

        # Settings changed while the pipeline was being set up are applied now.
        await call.attach(update_settings, end_call, type_text, describing, memory.compact_now)

        connected = asyncio.Event()

        async def watch_connection() -> None:
            """End a call whose client never connects, or whose audio stops coming:
            WebRTC itself can take half a minute to notice a vanished peer."""
            try:
                await asyncio.wait_for(connected.wait(), CONNECT_TIMEOUT)
            except TimeoutError:
                logger.warning(f"Call {pc_id}: the client did not connect in {CONNECT_TIMEOUT:g}s")
                await worker.cancel(reason="client never connected")
                return
            audio_in.last = time.monotonic()
            while True:
                await asyncio.sleep(1.0)
                if time.monotonic() - audio_in.last > SILENCE_TIMEOUT:
                    logger.warning(
                        f"Call {pc_id}: no audio from the client for {SILENCE_TIMEOUT:g}s; "
                        "the connection is gone"
                    )
                    await worker.cancel(reason="connection lost")
                    return

        errors = ErrorReporter(
            llm,
            tts,
            report,
            lambda message: background(end_call("tts", message)),
            llm_service=lambda: upstreams.service(server),
        )

        @worker.event_handler("on_pipeline_error")
        async def on_pipeline_error(worker: PipelineWorker, frame: ErrorFrame) -> None:
            errors.handle(frame)

        async def warm_up_all() -> None:
            targets = {"ollama": model, "chatterbox": tts.settings.voice}
            if isinstance(stt, ParakeetSTTService) and self.parakeet:
                # Loading Parakeet the first time takes seconds, downloading it
                # minutes; the page says which.
                if not await self.parakeet.downloaded():
                    targets["stt-download"] = PARAKEET_SIZES.get(config.parakeet or "", "")
                elif not self.parakeet.loaded:
                    targets["stt"] = PARAKEET
            await warm_up(targets)

        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client) -> None:
            connected.set()
            if engine_note:
                send({"type": "notice", "key": "stt", "message": engine_note})
            background(warm_up_all())
            # A session whose stored tail is over budget is folded now, in the
            # background; turns before it finishes use the full tail.
            memory.request_fold()

        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client) -> None:
            logger.info(f"Call {pc_id}: client disconnected")
            await worker.cancel(reason="client disconnected")

        # Sent now, and given to the page once the data channel opens.
        if first.problem:
            tell_fallback(first)
        background(watch_connection())
        return worker, memory
