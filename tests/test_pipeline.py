"""The call pipeline with fake STT/LLM/TTS: turn persistence, interruptions, history,
mid-call settings changes, typed messages and summary folding.

The pipeline is the real one minus the transport and speech-to-text: the real context
aggregators with the bot's turn recorder, the Ollama LLM service against a fake Ollama
whose streamed replies are scripted, and the Chatterbox TTS service against a fake
server. User turns are driven with the VAD and transcription frames the transport and
STT would produce.
"""

import asyncio
import io
import json
import wave

import httpx
import pytest
from pipecat.frames.frames import (
    LLMTextFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregatorParams,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from voicedm.bot import (
    ErrorReporter,
    TurnRecorder,
    TurnTimingObserver,
    UserTextInput,
    settings_frames,
)
from voicedm.memory import (
    SUMMARY_HEADER,
    CallMemory,
    Compaction,
    MemoryLLMService,
    build_context,
    chat_summariser,
    live_prefix,
    transcript,
)
from voicedm.ollama_llm import ThinkOption
from voicedm.photos import wrap
from voicedm.random_messages import Drawn, draw
from voicedm.replies import context_aggregators
from voicedm.sound_tags import DEFAULT_SOUND_TAG_PROMPT, spoken_system_prompt
from voicedm.storage import PHOTO, Storage, auto_title
from voicedm.tts_chatterbox import ChatterboxTTSService
from voicedm.unheard import SegmentTranscribedFrame, SpeechStopStrategy
from voicedm.upstream import Upstreams

TIMEOUT = 5.0
SERVERS = {
    "ollama.test": "http://ollama.test",
    "cpu.example.lan:11434": "http://cpu.example.lan:11434",
}
SENTENCE_SECONDS = 0.4  # audio the fake TTS server returns per sentence


async def eventually(check) -> None:
    """Poll the async ``check`` until it is true, for at most ``TIMEOUT`` seconds."""
    async with asyncio.timeout(TIMEOUT):
        while not await check():  # noqa: ASYNC110 - polling the database, no event to wait on
            await asyncio.sleep(0.01)


def ndjson(**piece) -> bytes:
    return json.dumps(piece).encode() + b"\n"


class Reply(httpx.AsyncByteStream):
    """One streamed ``/api/chat`` answer: text chunks; ``("think", text)`` for
    reasoning; a dict for more fields of a piece's message (``tool_calls``); an
    ``asyncio.Event`` holds the answer there until set; an exception is reported by
    Ollama in the middle of the answer. Notes whether the client closed it before
    the end."""

    def __init__(self, chunks: list) -> None:
        self.chunks = chunks
        self.finished = False
        self.closed_early = False

    async def __aiter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, asyncio.Event):
                await chunk.wait()
            elif isinstance(chunk, Exception):
                yield ndjson(error=str(chunk))
                return
            elif isinstance(chunk, tuple):
                yield ndjson(message={"role": "assistant", "content": "", "thinking": chunk[1]})
            elif isinstance(chunk, dict):
                yield ndjson(message={"role": "assistant", "content": "", **chunk}, done=False)
            else:
                yield ndjson(message={"role": "assistant", "content": chunk}, done=False)
        yield ndjson(
            message={"role": "assistant", "content": ""},
            done=True,
            prompt_eval_count=PROMPT_TOKENS,
            eval_count=7,
            load_duration=1000,
        )
        self.finished = True

    async def aclose(self) -> None:
        self.closed_early = not self.finished


PROMPT_TOKENS = 120  # what the fake Ollama reports for each prompt


class FakeOllama:
    """Ollama's native chat API, answering each request with the next scripted reply
    (a list for ``Reply``, or a whole ``httpx.Response`` such as an error). Records
    the server, model, options, ``think`` option (None when not sent), system
    instruction and messages of every request.

    A request whose ``think`` value is in ``refuse_think`` is refused as a real
    Ollama refuses ``think: true`` for a model it does not list as able to reason,
    without taking a reply; with ``refuse_tools``, a request with tools is refused as
    for a model whose template takes none. The ``tools`` of each request are
    recorded too (None when none were sent)."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.streams: list[Reply] = []
        self.refuse_think: set[bool] = set()
        self.refuse_tools = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        messages = body["messages"]
        system = messages[0]["content"] if messages and messages[0]["role"] == "system" else None
        self.requests.append(
            {
                "server": request.url.netloc.decode(),
                "model": body["model"],
                "stream": body["stream"],
                "options": body["options"],
                "keep_alive": body["keep_alive"],
                "think": body.get("think"),
                "tools": body.get("tools"),
                "system": system,
                "messages": messages[1:] if system is not None else messages,
            }
        )
        if "think" in body and body["think"] in self.refuse_think:
            error = f'"{body["model"]}" does not support thinking'
            return httpx.Response(400, json={"error": error})
        if "tools" in body and self.refuse_tools:
            error = f"registry.ollama.ai/library/{body['model']} does not support tools"
            return httpx.Response(400, json={"error": error})
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if isinstance(reply, str):  # a request not streamed (a summary in the chat)
            message = {"role": "assistant", "content": reply}
            return httpx.Response(200, json={"message": message, "done": True})
        stream = Reply(reply)
        self.streams.append(stream)
        return httpx.Response(200, stream=stream)


class PageWatch(BaseObserver):
    """What the LLM service sends the page in order with its text: each server
    message's data, and ``("text", ...)`` for each piece of the reply's text."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: list = []

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push or not isinstance(data.source, MemoryLLMService):
            return
        if isinstance(data.frame, RTVIServerMessageFrame):
            self.seen.append(data.frame.data)
        elif isinstance(data.frame, LLMTextFrame):
            self.seen.append(("text", data.frame.text))

    @property
    def counts(self) -> list[int]:
        """The counts of reasoned words, in the order they were sent."""
        return [m["words"] for m in self.seen if isinstance(m, dict) and m["type"] == "reasoning"]


class PlaybackOutput(BaseOutputTransport):
    """Output transport that "plays" audio in real time to nowhere.

    Like the WebRTC one, it releases the TTS text as its audio starts playing and
    drops what is queued when an interruption arrives, which is what lets the
    assistant aggregator know how much of a reply was spoken. Once the client is
    ``gone``, it plays nothing and lets the rest through at once, as the WebRTC one
    does without a client.
    """

    def __init__(self) -> None:
        super().__init__(TransportParams(audio_out_enabled=True))
        self.gone = False

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if self.gone:
            return False
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate / frame.num_channels)
        return True


def wav_bytes(seconds: float = SENTENCE_SECONDS, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x10" * int(rate * seconds))
    return buf.getvalue()


class Call:
    """One pipeline run against a session, with helpers to act as the user."""

    def __init__(
        self,
        store: Storage,
        session: dict,
        history: list[dict],
        replies,
        *,
        summarise=None,
        budget: int | None = None,
        tts_status: int = 200,
        tts_timeout: float = 2,
        compaction: Compaction | None = None,
        tools=None,
        tool_server=None,
        capabilities: list[str] | None = None,
        rng=None,
    ) -> None:
        self.tts_status = tts_status
        self.store = store
        self.session_id = session["id"]
        self.tts_requests: list[dict] = []
        self.tts_hosts: list[str] = []  # the voice server of each of them
        self.ollama = FakeOllama(replies)
        self.model = session["model"]
        # What the fake Ollama lists the model as able to do (None: it lists none).
        self.capabilities = capabilities
        # The tools' server (``tools.test``): request -> response, or an awaitable one.
        self.tool_server = tool_server
        self.tool_requests: list[httpx.Request] = []
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self._route))
        upstreams = Upstreams(
            SERVERS,
            {"tts.test": "http://tts.test"},
            self.http,
            tool_transport=httpx.MockTransport(self._tool),
        )
        self.notices: list[str] = []  # what the call told the page of the reasoning

        async def tool_source():
            return tools() if callable(tools) else tools

        self.llm = MemoryLLMService(
            summary=session["summary"],
            upstreams=upstreams,
            server="ollama.test",
            settings=MemoryLLMService.Settings(
                model=session["model"],
                system_instruction=spoken_system_prompt(
                    session["system_prompt"], session["sound_tags"], session["sound_tag_prompt"]
                ),
                context_size=session["context_size"],
                keep_alive=session["keep_alive"],
                reasoning=session["reasoning"],
            ),
            think=ThinkOption(notify=self.notices.append),
            tools=tool_source if tools is not None else None,
            on_tools_left_out=self.notices.append,
        )
        self.tts = ChatterboxTTSService(
            base_url="http://tts.test",
            voice=session["voice"],
            client=self.http,
            timeout=tts_timeout,
            expressions=session["expressions"],
            sound_tags=session["sound_tags"],
        )
        self.context = LLMContext(messages=build_context(session, history))
        self.saved = 0
        self.told: list[dict] = []  # what the memory told the page
        # Without a fixed budget, the one derived from the context size.
        self.memory = CallMemory(
            store,
            session,
            self.context,
            self.llm,
            summarise or self._no_summary,
            None if budget is None else lambda: budget,
            notify=self.told.append,
            in_chat=chat_summariser(self.llm, 5),
            compaction=lambda: compaction or Compaction.of(session),
        )

        @self.llm.event_handler("on_context_changed")
        async def on_context_changed(llm) -> None:
            self.memory.request_fold()  # as the bot does

        self.unheard: list[bool] = []  # what the call told the page of speech without words

        async def on_unheard(resume: bool) -> None:  # as the bot does
            self.unheard.append(resume)
            if resume:
                await self.recorder.resume()

        self.drawn: list[Drawn] = []  # the random messages the page was told of

        async def draw_for(text: str) -> Drawn | None:  # as the bot does
            return await draw(store, rng) if self.recorder.own_words(text) else None

        aggregators = context_aggregators(
            self.context,
            written=lambda: self.llm.written,
            rounds=lambda: self.llm.rounds,
            connected=lambda: not self.output.gone,
            user_params=LLMUserAggregatorParams(
                user_turn_strategies=UserTurnStrategies(
                    stop=[SpeechStopStrategy(user_speech_timeout=0.05)]
                ),
            ),
            on_unheard=on_unheard,
            # Rolled with ``rng``; without one, none is ever drawn.
            draw=draw_for if rng is not None else None,
            on_drawn=self.drawn.append,
        )
        self.aggregators = aggregators
        self.recorder = TurnRecorder(
            store,
            self.session_id,
            lambda: self.llm.settings.model,
            after_reply=self.memory.request_fold,
            on_saved=self._count_saved,
        )
        self.recorder.attach(aggregators)
        self.output = output = PlaybackOutput()
        self.typed = UserTextInput()
        pipeline = Pipeline(
            [self.typed, aggregators.user(), self.llm, self.tts, output, aggregators.assistant()]
        )
        self.timing = TurnTimingObserver({"llm": self.llm, "tts": self.tts}, output)
        self.page = PageWatch()
        self.worker = PipelineWorker(
            pipeline,
            params=PipelineParams(audio_out_sample_rate=24000, enable_metrics=True),
            enable_rtvi=False,
            idle_timeout_secs=None,
            observers=[self.timing, self.page],
        )
        self.reports: list[tuple[str, str]] = []
        self.gave_up: list[str] = []
        errors = ErrorReporter(
            self.llm, self.tts, lambda s, m: self.reports.append((s, m)), self.gave_up.append
        )

        @self.worker.event_handler("on_pipeline_error")
        async def on_error(worker, frame) -> None:
            errors.handle(frame)

        self.runner = WorkerRunner(handle_sigint=False)
        self._run: asyncio.Task | None = None

    def _count_saved(self) -> None:
        self.saved += 1

    @staticmethod
    async def _no_summary(previous: str, messages: list[dict]) -> str:
        raise AssertionError("no fold expected")

    def _route(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            return self.ollama(request)
        if request.url.path == "/api/tags":
            if self.capabilities is None:
                return httpx.Response(404)
            models = [{"name": self.model, "capabilities": self.capabilities}]
            return httpx.Response(200, json={"models": models})
        return self._tts(request)

    async def _tool(self, request: httpx.Request) -> httpx.Response:
        self.tool_requests.append(request)
        if self.tool_server is None:
            return httpx.Response(404)
        response = self.tool_server(request)
        return await response if asyncio.iscoroutine(response) else response

    def _tts(self, request: httpx.Request) -> httpx.Response:
        self.tts_requests.append(json.loads(request.content))
        self.tts_hosts.append(request.url.host)
        if self.tts_status != 200:
            return httpx.Response(self.tts_status, json={"detail": "the voice server broke"})
        return httpx.Response(200, content=wav_bytes())

    async def __aenter__(self) -> "Call":
        started = asyncio.Event()

        @self.worker.event_handler("on_pipeline_started")
        async def on_started(worker, frame) -> None:
            started.set()

        await self.runner.add_workers(self.worker)
        self._run = asyncio.create_task(self.runner.run())
        await asyncio.wait_for(started.wait(), TIMEOUT)
        self.memory.request_fold()  # as the bot does once the client connects
        return self

    async def __aexit__(self, *exc) -> None:
        # Like a hang-up: the client disconnects and the worker is cancelled.
        await self.worker.cancel()
        await asyncio.wait_for(self._run, TIMEOUT)
        await self.memory.close()
        await self.http.aclose()

    async def say(self, text: str, *more: str) -> None:
        """A user turn: speech starts, is transcribed (in pieces, with ``more``), and
        stops."""
        await self.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        for piece in (text, *more):
            frame = TranscriptionFrame(piece, "user", "2026-01-01T00:00:00Z")
            await self.worker.queue_frame(frame)
        await self.worker.queue_frame(VADUserStoppedSpeakingFrame())
        await self.worker.queue_frame(SegmentTranscribedFrame())

    async def noise(self, transcribed_after: float = 0.0, words: str | None = None) -> None:
        """Speech that voice detection hears, which the speech recogniser finishes
        ``transcribed_after`` seconds after it stopped: without words, or late with
        ``words``."""
        await self.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        await self.worker.queue_frame(VADUserStoppedSpeakingFrame())
        await asyncio.sleep(transcribed_after)
        if words:
            await self.worker.queue_frame(TranscriptionFrame(words, "user", "2026-01-01T00:00:00Z"))
        await self.worker.queue_frame(SegmentTranscribedFrame())

    async def type(self, text: str) -> None:
        """A message typed on the page during the call."""
        await self.typed.send(text)

    async def wait_for_messages(self, count: int) -> list[dict]:
        messages: list[dict] = []

        async def enough() -> bool:
            nonlocal messages
            messages = await self.store.messages(self.session_id)
            return len(messages) >= count

        await eventually(enough)
        return messages


@pytest.fixture
async def store(tmp_path):
    s = Storage(tmp_path / "test.db")
    yield s
    s.close()


def summary(messages: list[dict]) -> list[tuple]:
    return [(m["role"], m["content"], m["model"], m["interrupted"]) for m in messages]


async def test_turns_are_saved_with_role_and_model(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    replies = [["Hello", " there.", " How can I help?"]]
    async with Call(store, session, [], replies) as call:
        await call.say("Hi bot")
        messages = await call.wait_for_messages(2)
    assert summary(messages) == [
        ("user", "Hi bot", None, False),
        ("assistant", "Hello there. How can I help?", "model-a", False),
    ]
    assert call.ollama.requests[0]["system"] == "Be brief."
    assert {r["voice"] for r in call.tts_requests} == {"Alpha.wav"}
    stored = await store.get_session(session["id"])
    assert stored["title"] == "Hello there. How can I help?"
    assert call.saved == 2  # each message is announced once it is stored
    assert stored["updated_at"] == messages[-1]["created_at"]


async def test_history_continues_across_calls(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["Paris."]]) as call:
        await call.say("Capital of France?")
        await call.wait_for_messages(2)

    history = await store.messages(session["id"])
    async with Call(store, session, history, [["You asked about France."]]) as call:
        await call.say("What did I just ask?")
        messages = await call.wait_for_messages(4)
    assert call.ollama.requests[0]["messages"] == [
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "What did I just ask?"},
    ]
    assert [m["content"] for m in messages] == [
        "Capital of France?",
        "Paris.",
        "What did I just ask?",
        "You asked about France.",
    ]


async def into_second_sentence(call: Call) -> None:
    """Wait until the bot is half-way through playing the second sentence of a reply."""

    async def speaking() -> bool:
        return bool(call.tts_requests)

    await eventually(speaking)
    await asyncio.sleep(1.5 * SENTENCE_SECONDS)


# The TTS sentence aggregator needs the start of the next sentence to finish one, and
# the TTS service queues a sentence's text behind its audio, so the output transport
# releases it once the sentence has been played in full. "Spoken" therefore means the
# sentences that were played to the end.
STALLING_REPLY = ["The first sentence.", " The second sentence.", " The", "hold", " third."]


async def test_interrupted_reply_keeps_only_what_was_spoken(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set: the reply stalls in its third sentence
    replies = [[hold if c == "hold" else c for c in STALLING_REPLY], ["Sure."]]
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")
        await into_second_sentence(call)
        await call.say("Stop, something else")
        messages = await call.wait_for_messages(4)
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        ("assistant", "The first sentence.", "model-a", True),
        ("user", "Stop, something else", None, False),
        ("assistant", "Sure.", "model-a", False),
    ]
    # The next request sees the interrupted reply as far as it was spoken.
    assert call.ollama.requests[1]["messages"][1] == {
        "role": "assistant",
        "content": "The first sentence.",
    }
    # The interrupted request was stopped: its connection closed before the end.
    first, second = call.ollama.streams
    assert (first.closed_early, second.closed_early) == (True, False)


# The model's own spacing: paragraph breaks between the sentences.
WRITTEN_REPLY = ["Well.", "\n\nThe first", " sentence.", "\nThe second", " sentence.", " The"]
WRITTEN_TEXT = "Well.\n\nThe first sentence.\nThe second sentence."


def starts_with(request: dict, earlier: dict) -> bool:
    """Whether ``request`` sends what ``earlier`` sent, and more after it."""
    n = len(earlier["messages"])
    return request["system"] == earlier["system"] and request["messages"][:n] == earlier["messages"]


async def test_after_an_interruption_the_request_continues_the_one_before(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    history = [
        {"id": 1, "role": "user", "content": "Hello"},
        {"id": 2, "role": "assistant", "content": "Hi there."},
    ]
    hold = asyncio.Event()  # never set: the reply stalls in its fourth sentence
    replies = [[*WRITTEN_REPLY, hold, " third."], ["Sure."], ["Fine."]]
    async with Call(store, session, history, replies) as call:
        await call.say("Tell me a story")

        async def speaking() -> bool:
            return bool(call.tts_requests)

        await eventually(speaking)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        await call.say("Stop, something else")
        await call.wait_for_messages(4)
        await call.say("Thanks")
        messages = await call.wait_for_messages(6)
    first, second, third = call.ollama.requests
    assert starts_with(second, first) and starts_with(third, second)
    # The spoken part of the interrupted reply, exactly as the model wrote it: the
    # start of its text, up to the end of the last sentence played in full.
    assert second["messages"][len(first["messages"])] == {
        "role": "assistant",
        "content": WRITTEN_TEXT,
    }
    assert "".join(WRITTEN_REPLY).startswith(WRITTEN_TEXT)
    assert second["messages"][len(first["messages"]) + 1 :] == [
        {"role": "user", "content": "Stop, something else"}
    ]
    assert third["messages"][len(second["messages"])] == {"role": "assistant", "content": "Sure."}
    # The history keeps it with the spacing tidied, marked interrupted.
    assert (messages[1]["content"], messages[1]["interrupted"]) == (
        "Well. The first sentence. The second sentence.",
        True,
    )


async def test_a_reply_played_to_the_end_is_kept_as_the_model_wrote_it(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    written = ["*She smiles.*", "\n\nHello", " there.\n", "How are", " you?"]
    async with Call(store, session, [], [written, ["Good."]]) as call:
        await call.say("Hi")
        await call.wait_for_messages(2)
        await call.say("Fine")
        messages = await call.wait_for_messages(4)
    first, second = call.ollama.requests
    assert starts_with(second, first)
    assert second["messages"][1] == {"role": "assistant", "content": "".join(written)}
    assert messages[1]["content"] == "*She smiles.* Hello there. How are you?"


async def test_a_reply_interrupted_before_a_sentence_was_played_is_left_out(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()
    replies = [["The first sentence.", " The", hold, " second."], ["Sure."]]
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")

        async def speaking() -> bool:
            return bool(call.tts_requests)

        await eventually(speaking)
        await call.say("Stop")
        await call.wait_for_messages(3)
    first, second = call.ollama.requests
    assert starts_with(second, first)
    assert second["messages"][len(first["messages"]) :] == [{"role": "user", "content": "Stop"}]


async def test_hang_up_mid_reply_saves_the_spoken_part(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()
    replies = [[hold if c == "hold" else c for c in STALLING_REPLY]]
    async with Call(store, session, [], replies) as call:
        await call.say("Go on")
        await into_second_sentence(call)
    messages = await store.messages(session["id"])
    assert summary(messages) == [
        ("user", "Go on", None, False),
        ("assistant", "The first sentence.", "model-a", True),
    ]


async def test_hang_up_with_the_whole_reply_queued_saves_the_spoken_part(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [["The first sentence.", " The second sentence.", " The third sentence."]]
    # Written to the end: the rest waits to be played when the client leaves.
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")
        await into_second_sentence(call)
        call.output.gone = True  # hung up: the rest goes through unheard
        messages = await call.wait_for_messages(2)
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        ("assistant", "The first sentence.", "model-a", True),
    ]


# -- the next call on the session --


def ended_with(request: dict, reply: str | None = None) -> list[dict]:
    """The messages a call's context held after ``request`` and its ``reply``."""
    kept = [{"role": "assistant", "content": reply}] if reply else []
    return [*request["messages"], *kept]


async def next_call(store: Storage, session: dict, say: str = "Go on") -> dict:
    """A new call on ``session`` with one user turn: its first request."""
    history = await store.messages(session["id"])
    async with Call(store, session, history, [["Fine."]]) as call:
        await call.say(say)
        await call.wait_for_messages(len(history) + 2)
    return call.ollama.requests[0]


async def test_the_next_call_starts_with_the_text_the_last_call_ended_with(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    # The speech recogniser gives a long utterance in pieces, each with a space in
    # front; the model writes paragraphs and quotes.
    first_reply = ["*Nods.*", "\n\nThe keeper", ' said, "Come in."', "\n\nThe end."]
    second_reply = ["Biscuit\nbarks.", '\n\n"Quiet!"', " he says."]
    async with Call(store, session, [], [first_reply, second_reply]) as call:
        await call.say(" The keeper has a dog.", " It is called Biscuit.")
        await call.wait_for_messages(2)
        await call.type("Lovely.  Now,\nwhat does it do?")
        messages = await call.wait_for_messages(4)
    last = call.ollama.requests[-1]
    assert last["messages"][1] == {"role": "assistant", "content": "".join(first_reply)}
    # The history shows each message with its spacing tidied.
    assert [m["content"] for m in messages] == [
        "The keeper has a dog. It is called Biscuit.",
        '*Nods.* The keeper said, "Come in." The end.',
        "Lovely. Now, what does it do?",
        'Biscuit barks. "Quiet!" he says.',
    ]
    first = await next_call(store, session)
    assert first["system"] == last["system"]
    assert first["messages"] == [
        *ended_with(last, "".join(second_reply)),
        {"role": "user", "content": "Go on"},
    ]


async def test_after_an_interruption_and_a_hang_up_the_next_call_goes_on_from_there(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set
    replies = [[*WRITTEN_REPLY, hold, " third."], [hold]]
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")

        async def speaking() -> bool:
            return bool(call.tts_requests)

        await eventually(speaking)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        await call.say("Stop, something else")
        messages = await call.wait_for_messages(3)

        async def asked() -> bool:
            return len(call.ollama.requests) == 2

        await eventually(asked)
    # Hung up before any of the answer to "Stop" was heard.
    last = call.ollama.requests[-1]
    assert last["messages"][1] == {"role": "assistant", "content": WRITTEN_TEXT}
    assert messages[1]["interrupted"]
    first = await next_call(store, session)
    assert first["messages"] == [*ended_with(last), {"role": "user", "content": "Go on"}]


@pytest.mark.parametrize("gone", [False, True])
async def test_after_a_hang_up_mid_reply_the_next_call_has_it_as_far_as_it_was_heard(store, gone):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set
    # Stalled in its fourth sentence, or written to the end and waiting to be played.
    reply = [*WRITTEN_REPLY, " third."] if gone else [*WRITTEN_REPLY, hold, " third."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Tell me a story")

        async def speaking() -> bool:
            return bool(call.tts_requests)

        await eventually(speaking)
        await asyncio.sleep(3.5 * SENTENCE_SECONDS)  # three sentences have been played
        if gone:
            call.output.gone = True  # hung up: the rest goes through unheard
            await call.wait_for_messages(2)
    last = call.ollama.requests[-1]
    messages = await store.messages(session["id"])
    assert messages[1]["interrupted"]
    first = await next_call(store, session)
    assert first["messages"] == [
        *ended_with(last, WRITTEN_TEXT),
        {"role": "user", "content": "Go on"},
    ]


async def test_after_a_fold_the_next_call_starts_as_the_last_one_went_on(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    sid = session["id"]
    summarise = Summariser()
    replies = [[FIRST[1]], ["Answer two,\n\nwith", " some more words."], ["Three."]]
    async with Call(store, session, [], replies, summarise=summarise, budget=200) as call:
        await call.say(FIRST[0])
        await call.wait_for_messages(2)
        await call.say(SECOND[0])
        await call.wait_for_messages(4)

        async def folded() -> bool:
            return await stored_summary(store, sid) == "S1"

        await eventually(folded)
        await call.memory.wait()
        await call.say("Third?")
        await call.wait_for_messages(6)
    last = call.ollama.requests[-1]
    assert last["system"].endswith("\nS1")
    session = await store.get_session(sid)
    first = await next_call(store, session)
    assert first["system"] == last["system"]
    assert first["messages"] == [*ended_with(last, "Three."), {"role": "user", "content": "Go on"}]


# -- typed messages --


async def test_a_typed_message_is_a_user_turn_like_speech(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [["Paris."], ["Berlin."]]
    async with Call(store, session, [], replies) as call:
        await call.say("Capital of France?")
        await call.wait_for_messages(2)
        await call.type("And of Germany?")
        messages = await call.wait_for_messages(4)
    assert summary(messages) == [
        ("user", "Capital of France?", None, False),
        ("assistant", "Paris.", "model-a", False),
        ("user", "And of Germany?", None, False),
        ("assistant", "Berlin.", "model-a", False),
    ]
    # The model gets it as the user's turn, after what was said before.
    assert call.ollama.requests[1]["messages"][-2:] == [
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Germany?"},
    ]
    assert {r["input"] for r in call.tts_requests} == {"Paris.", "Berlin."}
    assert call.saved == 4


async def test_a_typed_message_interrupts_the_bot_like_speech(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set: the reply stalls in its third sentence
    replies = [[hold if c == "hold" else c for c in STALLING_REPLY], ["Sure."]]
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")
        await into_second_sentence(call)
        await call.type("Stop, something else")
        messages = await call.wait_for_messages(4)
    assert summary(messages) == [
        ("user", "Tell me a story", None, False),
        ("assistant", "The first sentence.", "model-a", True),
        ("user", "Stop, something else", None, False),
        ("assistant", "Sure.", "model-a", False),
    ]
    # The interrupted reply goes into the context, as far as it was spoken, before
    # the typed message.
    assert call.ollama.requests[1]["messages"][1:] == [
        {"role": "assistant", "content": "The first sentence."},
        {"role": "user", "content": "Stop, something else"},
    ]
    first, second = call.ollama.streams
    assert (first.closed_early, second.closed_early) == (True, False)


async def test_a_message_typed_while_the_user_speaks_joins_their_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["Both heard."]]) as call:
        await call.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        await call.type("Typed while talking.")
        # The turn does not end while the user is still speaking.
        await asyncio.sleep(0.3)
        assert call.ollama.requests == []
        await call.worker.queue_frame(TranscriptionFrame("Spoken words.", "user", "t"))
        await call.worker.queue_frame(VADUserStoppedSpeakingFrame())
        messages = await call.wait_for_messages(2)
    assert summary(messages) == [
        ("user", "Typed while talking. Spoken words.", None, False),
        ("assistant", "Both heard.", "model-a", False),
    ]
    assert len(call.ollama.requests) == 1


async def test_messages_typed_in_quick_succession_are_one_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["Got both."], ["Unexpected."]]) as call:
        await call.type("One.")
        await call.type("Two.")
        await call.wait_for_messages(2)
        await asyncio.sleep(0.3)  # time enough for a second turn, which must not come
    assert summary(await store.messages(session["id"])) == [
        ("user", "One. Two.", None, False),
        ("assistant", "Got both.", "model-a", False),
    ]
    assert len(call.ollama.requests) == 1


async def test_a_photo_s_description_is_a_user_turn_stored_as_a_photo(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    photo = wrap("A yellow sign reads BRIDGE CLOSED.")
    async with Call(store, session, [], [["Take the detour."], ["Sure."]]) as call:
        call.recorder.expect(photo, PHOTO)
        await call.type(photo)
        await call.wait_for_messages(2)
        await call.type("Which way is that?")
        messages = await call.wait_for_messages(4)
    assert [(m["role"], m["content"], m["kind"]) for m in messages] == [
        ("user", photo, PHOTO),
        ("assistant", "Take the detour.", None),
        ("user", "Which way is that?", None),
        ("assistant", "Sure.", None),
    ]
    # The model gets the description as the user's turn, as it is stored.
    assert call.ollama.requests[0]["messages"][-1] == {"role": "user", "content": photo}


async def test_a_photo_sent_while_the_user_speaks_joins_their_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    photo = wrap("A bar chart of apples sold per day.")
    async with Call(store, session, [], [["Tuesday sold most."]]) as call:
        await call.worker.queue_frame(VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        call.recorder.expect(photo, PHOTO)
        await call.type(photo)
        await call.worker.queue_frame(TranscriptionFrame("Which day was best?", "user", "t"))
        await call.worker.queue_frame(VADUserStoppedSpeakingFrame())
        messages = await call.wait_for_messages(2)
    assert [(m["content"], m["kind"]) for m in messages] == [
        (f"{photo} Which day was best?", PHOTO),
        ("Tuesday sold most.", None),
    ]


async def test_a_photo_in_the_owner_s_wording_is_kept_as_sent_and_shown_as_a_photo(store):
    """The model gets each photo in the wording it was sent in, as written (brackets,
    braces, lines); the message shows it in the built-in wording, so the page and the
    titles find the description, and keeps the text the model got, so the next call
    starts from it byte for byte. A wording changed between two photos changes only
    the later one."""
    session = await store.create_session("model-a", "Alpha.wav", "")
    first, second = "A yellow sign reads BRIDGE CLOSED.", "A bar chart of apples sold."
    sent = [
        wrap(first, wording="Photo, not my words:\n[{x}] {description}\n(end)"),
        wrap(second, continuous=True, wording="{description} ] seen {just now}"),
    ]
    shown = [wrap(first), wrap(second, continuous=True)]
    async with Call(store, session, [], [["Take the detour."], ["Tuesday."]]) as call:
        call.recorder.expect(sent[0], PHOTO, shown[0])
        await call.type(sent[0])
        await call.wait_for_messages(2)
        call.recorder.expect(sent[1], PHOTO, shown[1])
        await call.type(sent[1])
        messages = await call.wait_for_messages(4)
        live = call.context.get_messages()
    photos = [messages[0], messages[2]]
    assert [(m["content"], m["context_text"], m["kind"]) for m in photos] == [
        (shown[0], sent[0], PHOTO),
        (shown[1], sent[1], PHOTO),
    ]
    assert [auto_title(m["content"]) for m in photos] == [f"Photo: {first}", f"Photo: {second}"]
    # As written, in each request; the next call starts with the same messages.
    asked = [r["messages"][-1] for r in call.ollama.requests]
    assert asked == [{"role": "user", "content": text} for text in sent]
    later = build_context(session, messages)
    assert [m["content"] for m in later if m["role"] == "user"] == sent
    assert call.ollama.requests[1]["messages"][-3:] == later[:3]
    # A compaction in the chat finds the stored messages in the live context, and one
    # in a request of its own reads the photos with their descriptions.
    assert live_prefix(live, messages) == len(live)
    assert f"User: {shown[0]}" in transcript(messages)


async def test_settings_changes_apply_from_the_next_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "Old prompt.")
    replies = [["One."], ["Two."]]
    async with Call(store, session, [], replies) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        changes = {"model": "model-b", "voice": "Beta.wav", "system_prompt": ""}
        await call.worker.queue_frames(settings_frames(changes))
        await call.say("Second")
        messages = await call.wait_for_messages(4)
    # Pipecat keeps an empty system instruction as None: no system message either way.
    assert [(r["model"], r["system"] or "") for r in call.ollama.requests] == [
        ("model-a", "Old prompt."),
        ("model-b", ""),
    ]
    assert [r["voice"] for r in call.tts_requests] == ["Alpha.wav", "Beta.wav"]
    assert [m["model"] for m in messages if m["role"] == "assistant"] == ["model-a", "model-b"]


async def test_a_model_on_another_server_takes_the_call_there_from_the_next_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()
    replies = [["One."], ["Two", hold, " more."], ["Three."]]
    async with Call(store, session, [], replies) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")

        async def answering() -> bool:
            return len(call.ollama.requests) == 2

        await eventually(answering)
        # Picked while a reply is being written: that reply stays on the old server.
        changes = {"model": "model-b", "ollama_server": "cpu.example.lan:11434"}
        await call.worker.queue_frames(settings_frames(changes))
        await asyncio.sleep(0.1)
        hold.set()
        await call.wait_for_messages(4)
        await call.say("Third")
        messages = await call.wait_for_messages(6)
    assert [(r["server"], r["model"]) for r in call.ollama.requests] == [
        ("ollama.test", "model-a"),
        ("ollama.test", "model-a"),
        ("cpu.example.lan:11434", "model-b"),
    ]
    assert [m["model"] for m in messages if m["role"] == "assistant"] == [
        "model-a",
        "model-a",
        "model-b",
    ]


async def test_another_voice_server_takes_the_call_from_the_next_reply(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()
    replies = [["One."], ["Two. Still", hold, " two."], ["Three."]]
    async with Call(store, session, [], replies) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")

        async def speaking() -> bool:
            return len(call.tts_requests) == 2  # "Two." is on its way to the voice

        await eventually(speaking)
        # Picked while a reply is being spoken: all of it stays on the old server.
        changes = {
            "voice": "Beta.wav",
            "chatterbox_url": "http://tts-b.test",
            "chatterbox_service": "the voice server (Chatterbox) at tts-b.test",
        }
        await call.worker.queue_frames(settings_frames(changes))
        await asyncio.sleep(0.1)
        hold.set()
        await call.wait_for_messages(4)
        await call.say("Third")
        messages = await call.wait_for_messages(6)
    spoken = [
        (host, r["voice"], r["input"])
        for host, r in zip(call.tts_hosts, call.tts_requests, strict=True)
    ]
    assert spoken == [
        ("tts.test", "Alpha.wav", "One."),
        ("tts.test", "Alpha.wav", "Two."),
        ("tts.test", "Alpha.wav", "Still two."),
        ("tts-b.test", "Beta.wav", "Three."),
    ]
    replies = [(m["content"], m["interrupted"]) for m in messages if m["role"] == "assistant"]
    assert replies == [("One.", False), ("Two. Still two.", False), ("Three.", False)]


async def test_requests_carry_the_context_size_and_a_new_one_applies_next_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    assert (session["context_size"], session["keep_alive"]) == (4096, 7200)
    async with Call(store, session, [], [["One."], ["Two."], ["Three."]]) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.worker.queue_frames(settings_frames({"context_size": 8192}))
        await call.say("Second")
        await call.wait_for_messages(4)
        await call.worker.queue_frames(settings_frames({"keep_alive": -1}))
        await call.say("Third")
        await call.wait_for_messages(6)
    # The keep-alive time goes with every request, as the context size does.
    assert [(r["stream"], r["options"], r["keep_alive"]) for r in call.ollama.requests] == [
        (True, {"num_ctx": 4096}, 7200),
        (True, {"num_ctx": 8192}, 7200),
        (True, {"num_ctx": 8192}, -1),
    ]
    first = call.ollama.requests[0]
    assert (first["system"], first["messages"]) == (
        "Be brief.",
        [{"role": "user", "content": "First"}],
    )


@pytest.mark.parametrize("reasoning", ["default", "on"])
async def test_thinking_is_neither_spoken_nor_stored(store, reasoning):
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning=reasoning)
    reply = [("think", "The user greets me."), ("think", " Answer kindly."), "Hello", " there."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)

        async def logged() -> bool:
            return len(call.timing.turns) == 1

        await eventually(logged)
    assert messages[1]["content"] == "Hello there."
    assert " ".join(r["input"].strip() for r in call.tts_requests) == "Hello there."
    turn = call.timing.turns[0]
    # The reasoning ends the LLM's time to first byte; the first text comes after it.
    assert turn["ttfb_llm"] is not None and turn["first_text"] is not None


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            httpx.Response(404, json={"error": "model 'model-a' not found"}),
            "The model “model-a” is not available on the language model server (Ollama). "
            "Pick another in Settings.",
        ),
        (
            ["Half a", RuntimeError("out of memory")],
            "The language model server (Ollama) reported an error: out of memory. The context "
            "size may be too large for the server's memory: choose a smaller one in Settings, "
            "under Model (Context size).",
        ),
    ],
)
async def test_ollama_failures_are_reported_and_the_call_goes_on(store, reply, expected):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [reply, ["Better now."]]) as call:
        await call.say("Hello?")

        async def reported() -> bool:
            return bool(call.reports)

        await eventually(reported)
        await call.llm.set_usable(True)  # as a model change does after a missing model
        await call.say("Hello again?")
        messages = await call.wait_for_messages(3)
    assert call.reports == [("llm", expected)]
    assert messages[-1]["content"] == "Better now."


ACTED = ["*laughs*", " I can't", " believe it.", " *smiles*", " Well done.", " *sighs*"]
ACTED_TEXT = "*laughs* I can't believe it. *smiles* Well done. *sighs*"


async def test_actions_are_voiced_as_sounds_and_kept_as_written(store):
    session = await store.create_session("model-a", "Alpha.wav", "", expressions=True)
    async with Call(store, session, [], [ACTED]) as call:
        await call.say("Tell me")
        messages = await call.wait_for_messages(2)
    spoken = " ".join(r["input"].strip() for r in call.tts_requests)
    # Only the actions Chatterbox has a sound for change, and only in the request.
    assert spoken == "[laugh] I can't believe it. *smiles* Well done. [sigh]"
    assert messages[1]["content"] == ACTED_TEXT


async def test_an_action_cut_by_the_end_of_a_sentence_is_voiced(store):
    session = await store.create_session("model-a", "Alpha.wav", "", expressions=True)
    reply = ["*She", " sniffs loudly.*", " I'm fine,", " really."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Are you ill?")
        await call.wait_for_messages(2)
    # The sentence ends at the full stop, so the closing asterisk goes with the next one.
    assert [r["input"].strip() for r in call.tts_requests] == ["[sniff]", "* I'm fine, really."]


async def test_actions_are_read_as_written_by_default(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [ACTED]) as call:
        await call.say("Tell me")
        messages = await call.wait_for_messages(2)
    assert " ".join(r["input"].strip() for r in call.tts_requests) == ACTED_TEXT
    assert messages[1]["content"] == ACTED_TEXT


async def test_expressions_can_be_switched_during_a_call(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    async with Call(store, session, [], [["*sighs* One."], ["*sighs* Two."]]) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        call.tts.expressions = True
        await call.say("Second")
        await call.wait_for_messages(4)
    assert [r["input"].strip() for r in call.tts_requests] == ["*sighs* One.", "[sigh] Two."]


# -- sound tags the model is asked for --

TAGGED = ["[Laughs]", " I can't", " believe it.", " [smiles]", " Well done.", " [sigh]"]
TAGGED_TEXT = "[Laughs] I can't believe it. [smiles] Well done. [sigh]"


async def test_sound_tags_are_cleaned_for_the_voice_and_kept_as_written(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.", sound_tags=True)
    async with Call(store, session, [], [TAGGED]) as call:
        await call.say("Tell me")
        messages = await call.wait_for_messages(2)
    assert [r["input"].strip() for r in call.tts_requests] == [
        "[laugh] I can't believe it.",
        "Well done.",
        "[sigh]",
    ]
    assert messages[1]["content"] == TAGGED_TEXT
    # The model was asked for them, after the session's own prompt.
    assert call.ollama.requests[0]["system"] == f"Be brief.\n\n{DEFAULT_SOUND_TAG_PROMPT}"


async def test_tags_are_read_as_written_without_the_setting(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.", expressions=True)
    async with Call(store, session, [], [TAGGED]) as call:
        await call.say("Tell me")
        messages = await call.wait_for_messages(2)
    assert " ".join(r["input"].strip() for r in call.tts_requests) == TAGGED_TEXT
    assert messages[1]["content"] == TAGGED_TEXT
    assert call.ollama.requests[0]["system"] == "Be brief."


async def test_a_sentence_with_nothing_left_to_say_is_not_sent(store):
    session = await store.create_session("model-a", "Alpha.wav", "", sound_tags=True)
    reply = ["Fine.", " [shrugs].", " [nods]", "\n\n", "Go", " on", "."]
    async with Call(store, session, [], [reply, ["Next."]]) as call:
        await call.say("Well?")
        messages = await call.wait_for_messages(2)
        # The turn ended properly: the next one is answered.
        await call.say("And?")
        messages = await call.wait_for_messages(4)
    assert [r["input"].strip() for r in call.tts_requests] == ["Fine.", "Go on.", "Next."]
    # Stored as the sentences went by, the ones left unsaid too.
    assert messages[1]["content"] == "Fine. [shrugs]. [nods] Go on."
    assert not messages[1]["interrupted"]
    assert messages[3]["content"] == "Next."


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [(["Great", " job!", " [cheers]"], ["Great job!"]), (["[shrugs]."], [])],
)
async def test_a_reply_ending_with_nothing_to_say_ends_its_turn_at_once(store, reply, spoken):
    """Pipecat would wait for the TTS until its stop frame timeout, here a minute, and
    keep a reply without audio out of the history."""
    session = await store.create_session("model-a", "Alpha.wav", "", sound_tags=True)
    async with Call(store, session, [], [reply, ["Next."]], tts_timeout=60) as call:
        await call.say("I ran")
        messages = await call.wait_for_messages(2)
        await call.say("And?")
        messages = await call.wait_for_messages(4)
    assert [r["input"].strip() for r in call.tts_requests] == [*spoken, "Next."]
    assert messages[1]["content"] == "".join(reply)
    assert not messages[1]["interrupted"]


async def test_a_tag_cut_off_by_the_end_of_the_reply_is_not_spoken(store):
    session = await store.create_session("model-a", "Alpha.wav", "", sound_tags=True)
    reply = ["Watch", " this.", " [clear", " thro"]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Go")
        messages = await call.wait_for_messages(2)
    assert [r["input"].strip() for r in call.tts_requests] == ["Watch this."]
    assert messages[1]["content"] == "Watch this. [clear thro"


async def test_with_both_settings_actions_are_converted_then_tags_cleaned(store):
    session = await store.create_session(
        "model-a", "Alpha.wav", "", expressions=True, sound_tags=True
    )
    reply = ["*sighs*", " [Laughs]", " Fine.", " *smiles*", " [waves]", " Bye."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)
    assert [r["input"].strip() for r in call.tts_requests] == [
        "[sigh] [laugh] Fine.",
        "*smiles* Bye.",
    ]
    assert messages[1]["content"] == "*sighs* [Laughs] Fine. *smiles* [waves] Bye."


async def test_sound_tags_can_be_switched_and_changed_during_a_call(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.", sound_tags=True)
    replies = [["[laughs] One."], ["[laughs] Two."], ["[laughs] Three."]]
    async with Call(store, session, [], replies) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        changes = {"system_prompt": "Be brief.", "sound_tags": True, "sound_tag_prompt": "Tags!"}
        await call.worker.queue_frames(settings_frames(changes))
        await call.say("Second")
        await call.wait_for_messages(4)
        call.tts.sound_tags = False  # as the bot does with the frames below
        await call.worker.queue_frames(settings_frames({**changes, "sound_tags": False}))
        await call.say("Third")
        await call.wait_for_messages(6)
    systems = [r["system"] for r in call.ollama.requests]
    assert systems == [
        f"Be brief.\n\n{DEFAULT_SOUND_TAG_PROMPT}",
        "Be brief.\n\nTags!",
        "Be brief.",
    ]
    assert [r["input"].strip() for r in call.tts_requests] == [
        "[laugh] One.",
        "[laugh] Two.",
        "[laughs] Three.",
    ]


def test_settings_frames_only_for_changed_services():
    assert settings_frames({}) == []
    assert len(settings_frames({"voice": "v"})) == 1
    assert len(settings_frames({"model": "m", "system_prompt": "p"})) == 1
    assert len(settings_frames({"model": "m", "voice": "v"})) == 2
    # A new server goes ahead of the model, so no request pairs one with the other's.
    frames = settings_frames({"model": "m", "ollama_server": "cpu.example.lan:11434"})
    assert [type(f).__name__ for f in frames] == ["OllamaServerFrame", "LLMUpdateSettingsFrame"]
    assert frames[0].server == "cpu.example.lan:11434"
    # The context size goes to the LLM service with its other settings.
    (frame,) = settings_frames({"context_size": 8192, "system_prompt": "p"})
    assert (frame.delta.context_size, frame.delta.system_instruction) == (8192, "p")
    (frame,) = settings_frames({"keep_alive": 1800})
    assert frame.delta.keep_alive == 1800
    (frame,) = settings_frames({"reasoning": "off"})
    assert frame.delta.reasoning == "off"


# -- reasoning --


async def test_requests_ask_for_reasoning_as_set_and_a_change_applies_next_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    assert session["reasoning"] == "default"
    async with Call(store, session, [], [["One."], ["Two."], ["Three."]]) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.worker.queue_frames(settings_frames({"reasoning": "on"}))
        await call.say("Second")
        await call.wait_for_messages(4)
        await call.worker.queue_frames(settings_frames({"reasoning": "off"}))
        await call.say("Third")
        await call.wait_for_messages(6)
    # The model and its context size stay as they were: nothing is reloaded.
    assert [(r["think"], r["model"], r["options"]) for r in call.ollama.requests] == [
        (None, "model-a", {"num_ctx": 4096}),
        (True, "model-a", {"num_ctx": 4096}),
        (False, "model-a", {"num_ctx": 4096}),
    ]
    assert call.notices == []


async def test_a_refused_reasoning_setting_is_left_out_for_the_rest_of_the_call(store):
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning="on")
    replies = [["One."], ["Two."], ["Three."]]
    async with Call(store, session, [], replies) as call:
        call.ollama.refuse_think = {True}  # a model not listed as able to reason
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")
        await call.wait_for_messages(4)
        # Another model is asked again: what one model refused says nothing of it.
        await call.worker.queue_frames(settings_frames({"model": "model-b"}))
        call.ollama.refuse_think = set()
        await call.say("Third")
        messages = await call.wait_for_messages(6)
    # The refused request went once more without the option; the next reply was
    # one request only.
    assert [(r["model"], r["think"]) for r in call.ollama.requests] == [
        ("model-a", True),
        ("model-a", None),
        ("model-a", None),
        ("model-b", True),
    ]
    assert [m["content"] for m in messages if m["role"] == "assistant"] == [
        "One.",
        "Two.",
        "Three.",
    ]
    assert call.reports == []  # no error: the call went on as if nothing happened
    # The server only said it does not take the option, not that the model cannot
    # reason.
    assert call.notices == [
        "The server does not take Reasoning “On” for the model “model-a”, so the setting "
        "is left out and the model does what it does by default."
    ]


async def test_a_model_refused_on_that_reasons_by_default_is_said_to(store):
    """A model whose template reasons although its server does not list it as able
    to: "On" is refused, and without it the model reasons all the same. Off is taken
    and stops it."""
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning="on")
    replies = [
        [("think", "The user greets me."), "Hello."],
        [("think", "Again."), "Hi."],
        ["Hey."],
    ]
    async with Call(store, session, [], replies) as call:
        call.ollama.refuse_think = {True}
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")
        await call.wait_for_messages(4)
        await call.worker.queue_frames(settings_frames({"reasoning": "off"}))
        await call.say("Third")
        messages = await call.wait_for_messages(6)
    assert [r["think"] for r in call.ollama.requests] == [True, None, None, False]
    assert [m["content"] for m in messages if m["role"] == "assistant"] == [
        "Hello.",
        "Hi.",
        "Hey.",
    ]
    # Told first what the server said, then, once the reply showed it, that the
    # model reasons anyway; not again after the second reply.
    assert call.notices == [
        "The server does not take Reasoning “On” for the model “model-a”, so the setting "
        "is left out and the model does what it does by default.",
        "The server does not take Reasoning “On” for the model “model-a”, so the setting "
        "is left out; the model reasons anyway, as it does by default.",
    ]
    assert call.llm.think.reasoned == {("ollama.test", "model-a")}


async def test_a_refused_off_is_left_out_too(store):
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning="off")
    async with Call(store, session, [], [["One."], ["Two."]]) as call:
        call.ollama.refuse_think = {False}  # as an Ollama of another version might
        await call.say("First")
        await call.wait_for_messages(2)
        await call.say("Second")
        await call.wait_for_messages(4)
    assert [r["think"] for r in call.ollama.requests] == [False, None, None]
    assert call.reports == []
    assert call.notices == [
        "The server does not take Reasoning “Off” for the model “model-a”, so the setting "
        "is left out and the model does what it does by default."
    ]


async def test_reasoning_written_into_the_answer_is_neither_spoken_nor_stored(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    # Tags split across pieces, as tokens come.
    reply = ["<thi", "nk>The user greets me.", " Be kind.</th", "ink>Hello", " there."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)
    assert messages[1]["content"] == "Hello there."
    assert " ".join(r["input"].strip() for r in call.tts_requests) == "Hello there."
    assert call.notices == []


async def test_a_model_that_reasons_when_asked_not_to_is_no_longer_asked(store):
    """Its template closes an empty reasoning block and it reasons on anyway, ending
    with a lone closing tag; without the option, Ollama keeps its reasoning apart."""
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning="off")
    first = ["The user greets me, so I greet back\n</think>\n\nHello", " there."]
    second = [("think", "Again a greeting."), "Hi", " again."]
    async with Call(store, session, [], [first, second]) as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)
        await call.say("Hi again")
        messages = await call.wait_for_messages(4)
    assert [m["content"] for m in messages if m["role"] == "assistant"] == [
        "Hello there.",
        "Hi again.",
    ]
    assert [r["think"] for r in call.ollama.requests] == [False, None]
    assert call.notices == [
        "The model “model-a” reasons even when asked not to, so the Reasoning setting is "
        "left out and its reasoning is kept apart, unspoken."
    ]


async def test_reasoned_words_are_counted_and_sent_to_the_page_not_the_reasoning(store):
    session = await store.create_session("model-a", "Alpha.wav", "", reasoning="on")
    # A word cut in two between pieces counts once.
    reply = [("think", "The user greets"), ("think", " me. Answer kin"), ("think", "dly."), "Hi."]
    async with Call(store, session, [], [reply, ["Plain."]]) as call:
        await call.say("Hi")
        await call.wait_for_messages(2)
        await call.say("Again")
        await call.wait_for_messages(4)
    # The first count at once, the next ones at most every half second, and the
    # last one before the answer's first text. A reply without reasoning sends none.
    assert call.page.seen == [
        {"type": "reasoning", "words": 3},
        {"type": "reasoning", "words": 6},
        ("text", "Hi."),
        ("text", "Plain."),
    ]


async def test_reasoning_written_into_the_answer_is_counted_too(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    # Tags and a word cut between pieces.
    reply = ["<thi", "nk>The user gre", "ets me.</th", "ink>Hello", " there."]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Hi")
        messages = await call.wait_for_messages(2)
    assert messages[1]["content"] == "Hello there."
    assert call.page.counts == [3, 4]
    assert call.page.seen.index({"type": "reasoning", "words": 4}) < call.page.seen.index(
        ("text", "Hello")
    )


async def test_an_interrupted_reasoning_reply_sends_nothing_more(store):
    """The user speaks while the model still reasons: the request stops, no count of
    it comes after, and the next reply counts from nothing."""
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()  # never set: the model reasons on until stopped
    first = [("think", "Let me think about"), ("think", " this"), hold, "Never."]
    async with Call(store, session, [], [first, [("think", "Short."), "Okay."]]) as call:
        await call.say("Tell me")

        async def reasoning() -> bool:
            return bool(call.page.counts)

        await eventually(reasoning)
        await call.say("Stop")
        messages = await call.wait_for_messages(3)
    assert [m["content"] for m in messages] == ["Tell me", "Stop", "Okay."]
    assert call.ollama.streams[0].closed_early
    assert call.page.seen == [
        {"type": "reasoning", "words": 4},
        {"type": "reasoning", "words": 1},
        ("text", "Okay."),
    ]


async def test_a_failed_reasoning_reply_sends_its_last_count(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    reply = [("think", "Let me"), ("think", " see"), RuntimeError("out of memory")]
    async with Call(store, session, [], [reply]) as call:
        await call.say("Hello?")

        async def reported() -> bool:
            return bool(call.reports)

        await eventually(reported)
    assert call.page.counts == [2, 3]


# -- summary memory --


class Summariser:
    """Records each summarisation request; answers "S1", "S2", ... once ``release`` is
    set."""

    def __init__(self, release: asyncio.Event | None = None) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.release = release

    async def __call__(self, previous: str, messages: list[dict]) -> str:
        self.calls.append((previous, [m["content"] for m in messages]))
        if self.release:
            await self.release.wait()
        return f"S{len(self.calls)}"


def is_extension(longer: dict, shorter: dict) -> bool:
    """Whether request ``longer`` starts with all of ``shorter`` (same system
    instruction, same messages) and adds to it: what keeps Ollama's cache valid."""
    n = len(shorter["messages"])
    return (
        longer["system"] == shorter["system"]
        and longer["messages"][:n] == shorter["messages"]
        and len(longer["messages"]) > n
    )


async def stored_summary(store: Storage, session_id: int) -> str:
    return (await store.get_session(session_id))["summary"]


FIRST = ("First question here, with some more words", "Answer one, with some more words.")
SECOND = ("Second question, also with more words.", "Answer two, with some more words.")


async def test_fold_mid_call_between_turns_keeps_the_prefix_stable(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    sid = session["id"]
    summarise = Summariser()
    replies = [[FIRST[1]], [SECOND[1]], ["Three."], ["Four."]]
    # An exchange is 74 characters, 104 with 15 for each message: one fits in the
    # budget, two do not. After the fold, the next two short ones still fit.
    async with Call(store, session, [], replies, summarise=summarise, budget=200) as call:
        await call.say(FIRST[0])
        await call.wait_for_messages(2)
        await call.say(SECOND[0])
        await call.wait_for_messages(4)

        async def folded() -> bool:
            return await stored_summary(store, sid) == "S1"

        await eventually(folded)
        await call.memory.wait()
        await call.say("Third?")
        await call.wait_for_messages(6)
        await call.say("Fourth?")
        messages = await call.wait_for_messages(8)

    first, second, third, fourth = call.ollama.requests
    # No fold between the first two turns: the second request extends the first.
    assert first["system"] == "Be brief."
    assert is_extension(second, first)
    # The older half (the first exchange) was folded into one summarisation request.
    assert summarise.calls == [("", list(FIRST))]
    assert third["system"] == f"Be brief.\n\n{SUMMARY_HEADER}\nS1"
    assert [m["content"] for m in third["messages"]] == [*SECOND, "Third?"]
    # And from there on, turns extend the prompt again.
    assert is_extension(fourth, third)
    # Nothing is deleted; the summary covers up to the first reply.
    assert len(messages) == 8
    stored = await store.get_session(sid)
    assert (stored["summary"], stored["summary_upto"]) == ("S1", messages[1]["id"])


async def test_typed_messages_are_folded_like_spoken_ones(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    summarise = Summariser()
    replies = [[FIRST[1]], [SECOND[1]], ["Three."]]
    async with Call(store, session, [], replies, summarise=summarise, budget=200) as call:
        await call.type(FIRST[0])
        await call.wait_for_messages(2)
        await call.type(SECOND[0])
        await call.wait_for_messages(4)

        async def folded() -> bool:
            return await stored_summary(store, session["id"]) == "S1"

        await eventually(folded)
        await call.memory.wait()
        await call.type("Third?")
        await call.wait_for_messages(6)
    assert summarise.calls == [("", list(FIRST))]
    assert [m["content"] for m in call.ollama.requests[2]["messages"]] == [*SECOND, "Third?"]


async def test_fold_finishing_during_a_turn_switches_after_it(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    sid = session["id"]
    await store.add_message(sid, "user", "Earlier question")
    await store.add_message(sid, "assistant", "Earlier answer.", model="model-a")
    history = await store.messages(sid)
    release, hold = asyncio.Event(), asyncio.Event()
    summarise = Summariser(release)
    replies = [["Cats purr."], ["Dogs", hold, " bark."], ["Birds sing."]]
    # 31 characters (61 with 15 for each message) at the start fit; the first exchange
    # takes it over 110.
    async with Call(store, session, history, replies, summarise=summarise, budget=110) as call:
        await call.say("Tell me about cats")
        await call.wait_for_messages(4)

        async def summarising() -> bool:
            return bool(summarise.calls)

        await eventually(summarising)
        # The next turn starts while the summary is being written...
        await call.say("And dogs?")

        async def answering() -> bool:
            return len(call.ollama.requests) == 2

        await eventually(answering)
        # ...and the summary is stored while that turn is being answered.
        release.set()

        async def folded() -> bool:
            return await stored_summary(store, sid) == "S1"

        await eventually(folded)
        assert (await store.get_session(sid))["summary_upto"] == history[1]["id"]
        await asyncio.sleep(0.2)
        # The turn in flight keeps the old context until its answer is done...
        assert call.context.messages[0]["content"] == "Earlier question"
        # ...so the page has heard that the fold ended, not that it was switched in.
        assert [m["state"] for m in call.told] == ["started", "done"]
        assert call.told[1]["summary"] == "S1"
        hold.set()
        await call.wait_for_messages(6)
        await call.memory.wait()
        assert [m["state"] for m in call.told] == ["started", "done", "switched"]
        await call.say("And birds?")
        messages = await call.wait_for_messages(8)

    # (The last exchange takes the context over budget again, so a second fold may
    # start as the call ends.)
    assert summarise.calls[0] == ("", ["Earlier question", "Earlier answer."])
    second, third = call.ollama.requests[1:]
    assert second["system"] is None
    assert [m["content"] for m in second["messages"]] == [
        "Earlier question",
        "Earlier answer.",
        "Tell me about cats",
        "Cats purr.",
        "And dogs?",
    ]
    # The turn that ran during the fold is not lost: its messages follow the kept ones.
    assert third["system"] == f"{SUMMARY_HEADER}\nS1"
    assert [m["content"] for m in third["messages"]] == [
        "Tell me about cats",
        "Cats purr.",
        "And dogs?",
        "Dogs bark.",
        "And birds?",
    ]
    assert [m["content"] for m in messages][-4:] == [
        "And dogs?",
        "Dogs bark.",
        "And birds?",
        "Birds sing.",
    ]


def summary_answer(text: str) -> httpx.Response:
    """Ollama's answer to a request that is not streamed, such as a summary's."""
    return httpx.Response(200, json={"message": {"role": "assistant", "content": text}})


async def test_a_fold_in_the_chat_asks_the_start_of_the_last_reply_request(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    sid = session["id"]
    written = "Answer one.\n\nWith some more words."
    replies = [["Answer one.\n\n", "With some more words."], [SECOND[1]]]
    replies += [summary_answer("<think>Hm.</think>Asked twice."), ["Three."]]
    compaction = Compaction("chat", prompt="Sum up.")
    async with Call(store, session, [], replies, budget=200, compaction=compaction) as call:
        await call.say(FIRST[0])
        await call.wait_for_messages(2)
        await call.say(SECOND[0])
        await call.wait_for_messages(4)

        async def folded() -> bool:
            return await stored_summary(store, sid) == "Asked twice."

        await eventually(folded)
        await call.memory.wait()
        await call.say("Third?")
        messages = await call.wait_for_messages(6)

    first, second, summary, third = call.ollama.requests
    assert not summary["stream"]
    # The reply request up to the last folded message, as it was sent, with the
    # reply as the model wrote it (stored as spoken)...
    assert summary["system"] == second["system"] == "Be brief."
    assert summary["messages"][:2] == second["messages"][:2]
    assert summary["messages"][1]["content"] == written != messages[1]["content"]
    # ...and the instruction after it, with the same options.
    assert summary["messages"][2:] == [{"role": "user", "content": "Sum up."}]
    for key in ("server", "model", "options", "keep_alive", "think"):
        assert summary[key] == second[key]
    assert third["system"] == f"Be brief.\n\n{SUMMARY_HEADER}\nAsked twice."
    assert [m["content"] for m in third["messages"]] == [*SECOND, "Third?"]
    assert [m["state"] for m in call.told] == ["started", "done", "switched"]


async def test_compacting_now_during_a_reply_switches_after_it(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    sid = session["id"]
    for role, text in [("user", "Earlier question"), ("assistant", "Earlier answer.")]:
        await store.add_message(sid, role, text, model="model-a" if role == "assistant" else None)
    history = await store.messages(sid)
    hold = asyncio.Event()
    replies = [["Dogs", hold, " bark."], summary_answer("Asked earlier."), ["Birds sing."]]
    compaction = Compaction("chat", keep=0, prompt="Sum up.")
    async with Call(store, session, history, replies, compaction=compaction) as call:
        await call.say("And dogs?")

        async def answering() -> bool:
            return len(call.ollama.requests) == 1

        await eventually(answering)
        # Asked for while the reply is being written: well under the budget.
        assert await call.memory.compact_now() is None

        async def folded() -> bool:
            return await stored_summary(store, sid) == "Asked earlier."

        await eventually(folded)
        await asyncio.sleep(0.2)
        # The reply under way keeps its context until it is done.
        assert call.context.messages[0]["content"] == "Earlier question"
        assert [m["state"] for m in call.told] == ["started", "done"]
        hold.set()
        await call.wait_for_messages(4)
        await call.memory.wait()
        assert [m["state"] for m in call.told] == ["started", "done", "switched"]
        await call.say("And birds?")
        await call.wait_for_messages(6)

    reply, summary, after = call.ollama.requests
    # Keeping none folds up to the last reply: the question in flight stays.
    assert summary["messages"] == [*reply["messages"][:2], {"role": "user", "content": "Sum up."}]
    assert after["system"] == f"{SUMMARY_HEADER}\nAsked earlier."
    assert [m["content"] for m in after["messages"]] == ["And dogs?", "Dogs bark.", "And birds?"]


async def test_call_starts_from_the_summary_and_the_messages_after_it(store):
    session = await store.create_session("model-a", "Alpha.wav", "Be brief.")
    sid = session["id"]
    for role, text in [("user", "My cat is Tom."), ("assistant", "Nice."), ("user", "Hi again")]:
        await store.add_message(sid, role, text, model="model-a" if role == "assistant" else None)
    history = await store.messages(sid)
    await store.set_summary(sid, "The user's cat is called Tom.", history[1]["id"])
    session = await store.get_session(sid)
    async with Call(store, session, history, [["Hello."]]) as call:
        await call.say("What is my cat called?")
        await call.wait_for_messages(5)
    request = call.ollama.requests[0]
    assert request["system"] == f"Be brief.\n\n{SUMMARY_HEADER}\nThe user's cat is called Tom."
    # Two user messages in a row (a reply that was never spoken) are replayed as they are.
    assert request["messages"] == [
        {"role": "user", "content": "Hi again"},
        {"role": "user", "content": "What is my cat called?"},
    ]


async def test_over_budget_session_is_folded_after_connect(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    sid = session["id"]
    for i in range(3):
        await store.add_message(sid, "user", f"Question number {i}")
        await store.add_message(sid, "assistant", f"Answer number {i}.", model="model-a")
    history = await store.messages(sid)
    summarise = Summariser()
    async with Call(store, session, history, [["Yes."]], summarise=summarise, budget=110) as call:
        await call.memory.wait()
        await call.say("Still there?")
        await call.wait_for_messages(8)
    assert summarise.calls == [
        ("", ["Question number 0", "Answer number 0.", "Question number 1", "Answer number 1."])
    ]
    assert [m["content"] for m in call.ollama.requests[0]["messages"]] == [
        "Question number 2",
        "Answer number 2.",
        "Still there?",
    ]


async def test_settings_change_keeps_the_summary(store):
    session = await store.create_session("model-a", "Alpha.wav", "Old prompt.")
    await store.set_summary(session["id"], "Earlier things.", 0)
    session = await store.get_session(session["id"])
    async with Call(store, session, [], [["One."], ["Two."]]) as call:
        await call.say("First")
        await call.wait_for_messages(2)
        await call.worker.queue_frames(settings_frames({"system_prompt": "New prompt."}))
        await call.say("Second")
        await call.wait_for_messages(4)
    assert [r["system"] for r in call.ollama.requests] == [
        f"Old prompt.\n\n{SUMMARY_HEADER}\nEarlier things.",
        f"New prompt.\n\n{SUMMARY_HEADER}\nEarlier things.",
    ]


# -- the memory budget follows the context size --

LONG = " ".join(["word"] * 300)  # about 1500 characters


async def long_history(store: Storage, sid: int, exchanges: int) -> list[dict]:
    for i in range(exchanges):
        await store.add_message(sid, "user", f"Question {i}: {LONG}")
        await store.add_message(sid, "assistant", f"Answer {i}: {LONG}", model="model-a")
    return await store.messages(sid)


async def test_a_session_reopened_with_a_smaller_context_folds_after_connect(store):
    # Four exchanges are about 12000 characters: within 8192 tokens, not 4096.
    session = await store.create_session("model-a", "Alpha.wav", "", context_size=8192)
    history = await long_history(store, session["id"], 4)
    summarise = Summariser()
    async with Call(store, session, history, [], summarise=summarise):
        await asyncio.sleep(0.2)
    assert summarise.calls == []

    session = await store.update_session(session["id"], context_size=4096)
    async with Call(store, session, history, [], summarise=summarise) as call:
        await call.memory.wait()
    assert len(summarise.calls) == 1
    assert len(summarise.calls[0][1]) == 4  # the older half


async def test_a_smaller_context_mid_call_folds_before_the_next_turn(store):
    session = await store.create_session("model-a", "Alpha.wav", "", context_size=8192)
    history = await long_history(store, session["id"], 4)
    summarise = Summariser()
    async with Call(store, session, history, [["Yes."]], summarise=summarise) as call:
        await call.memory.wait()
        assert summarise.calls == []
        await call.worker.queue_frames(settings_frames({"context_size": 4096}))

        async def folded() -> bool:
            return await stored_summary(store, session["id"]) == "S1"

        await eventually(folded)
        await call.memory.wait()
        await call.say("Still there?")
        await call.wait_for_messages(10)
    request = call.ollama.requests[0]
    assert request["options"] == {"num_ctx": 4096}
    assert request["system"] == f"{SUMMARY_HEADER}\nS1"
    assert len(request["messages"]) == 5


async def test_a_longer_system_prompt_mid_call_folds(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    history = await long_history(store, session["id"], 2)  # about 6000 characters
    summarise = Summariser()
    async with Call(store, session, history, [], summarise=summarise) as call:
        await call.memory.wait()
        assert summarise.calls == []
        prompt = "Be kind. " * 500  # 4500 characters leave too little for the history
        await call.worker.queue_frames(settings_frames({"system_prompt": prompt}))

        async def folded() -> bool:
            return await stored_summary(store, session["id"]) == "S1"

        await eventually(folded)


async def test_a_model_loaded_with_less_context_than_asked_folds_to_fit(store):
    session = await store.create_session("model-a", "Alpha.wav", "", context_size=8192)
    history = await long_history(store, session["id"], 4)
    summarise = Summariser()
    async with Call(store, session, history, [], summarise=summarise) as call:
        await call.memory.wait()
        assert summarise.calls == []
        # What the bot does when Ollama's list of loaded models says so.
        call.llm.note_loaded_context("model-a", 8192, 4096)
        assert call.llm.window == 4096
        call.memory.request_fold()
        await call.memory.wait()
    assert len(summarise.calls) == 1


# -- latency logging and errors in a running call --


async def test_turn_timing_in_a_call_with_an_interruption(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    hold = asyncio.Event()
    replies = [[hold if c == "hold" else c for c in STALLING_REPLY], ["Sure."]]
    async with Call(store, session, [], replies) as call:
        await call.say("Tell me a story")
        await into_second_sentence(call)
        await call.say("Stop, something else")
        await call.wait_for_messages(4)

        async def logged() -> bool:
            return len(call.timing.turns) == 2

        await eventually(logged)
    first, second = call.timing.turns
    assert (first["interrupted"], second["interrupted"]) == (True, False)
    for turn in (first, second):
        assert 0 < turn["turn_end"] <= turn["first_text"] <= turn["first_audio"]
        assert turn["ttfb_tts"] is not None
    assert second["llm_end"] is not None
    # The second turn's times are its own, not the interrupted reply's.
    assert second["first_audio"] < 2.0


async def test_speech_that_keeps_failing_ends_the_call(store):
    session = await store.create_session("model-a", "Alpha.wav", "")
    replies = [["One. Two. Three. Four."]]
    async with Call(store, session, [], replies, tts_status=500) as call:
        await call.say("Count to four")

        async def gave_up() -> bool:
            return bool(call.gave_up)

        await eventually(gave_up)
    assert len(call.tts_requests) >= 3
    service, message = call.reports[0]
    assert service == "tts"
    assert "HTTP 500" in message and "the voice server broke" in message
