"""Pipecat TTS service for the Chatterbox TTS server.

The server's OpenAI-style ``/v1/audio/speech`` endpoint returns a complete WAV file
per request (``wav``, ``mp3`` or ``opus``; no raw PCM), so this service asks for
``wav`` once per sentence, parses the RIFF header and yields 16-bit PCM frames.
Pipecat's sentence aggregation feeds it text, and the base class resamples the
frames if the server's rate differs from the pipeline's output rate.

With ``expressions`` on, actions the model wrote such as ``*laughs*`` go to the server
as its sound tags (``[laugh]``). Only the request changes: the text the pipeline
records as spoken, and so the transcript and the history, stay as the model wrote it.

With ``sound_tags`` on (the model is asked for the tags, see ``sound_tags``), the tags
in brackets are cleaned after that: near misses such as ``[laughs]`` become the tag,
other short ones are left out, and a sentence with nothing left to say is not sent.

The voice server is a setting like the voice (``base_url``, with ``service``: how
messages name it), so a call moved to another Chatterbox server takes the server and
its voice in one settings update, between two sentences.
"""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

import httpx
import numpy as np
from loguru import logger
from pipecat.frames.frames import ControlFrame, ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import NOT_GIVEN, NotGiven, TTSSettings
from pipecat.services.tts_service import TTSService

from voicedm.expressions import with_sound_tags
from voicedm.sound_tags import clean_tags
from voicedm.upstream import CHATTERBOX, NO_KEEP_ALIVE, UpstreamError, error_detail, explain

SPEECH_PATH = "/v1/audio/speech"
CHUNK_SECONDS = 0.2  # audio per yielded frame
STOP_FRAME_MARGIN = 1.0  # seconds
# Silence that stands in for a sentence with nothing left to say (see ``run_tts``).
NOTHING_SECONDS = 0.01


@dataclass
class SpeakNowFrame(ControlFrame):
    """The reply's text so far is all there is for a while (a tool is being called):
    the voice speaks the text it holds back until it sees how the next words go on,
    rather than wait for them. Goes no further than the TTS service."""


class WavError(ValueError):
    """The response is not a WAV file this service can play."""


@dataclass(frozen=True)
class PcmAudio:
    pcm: bytes  # 16-bit signed little-endian, mono
    sample_rate: int


def parse_wav(data: bytes) -> PcmAudio:
    """Extract mono 16-bit PCM from a WAV file.

    Walks the RIFF chunks instead of assuming a 44-byte header, so extra chunks
    (``LIST``, ``fact``, ...) and ``WAVE_FORMAT_EXTENSIBLE`` headers are fine.
    Multi-channel audio is mixed down to mono; other sample widths are rejected.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise WavError(f"not a WAV file (starts with {data[:12]!r})")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            rate = wav.getframerate()
            pcm = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as e:
        raise WavError(f"unreadable WAV: {e}") from e
    if rate <= 0:
        raise WavError(f"invalid WAV sample rate: {rate}")
    if width != 2:
        raise WavError(f"unsupported WAV sample width: {8 * width} bits (need 16)")
    if channels > 1:
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % (2 * channels)], dtype="<i2")
        pcm = samples.reshape(-1, channels).mean(axis=1).astype("<i2").tobytes()
    return PcmAudio(pcm=pcm, sample_rate=rate)


@dataclass
class ChatterboxSettings(TTSSettings):
    """The TTS settings, with the Chatterbox server the sentences go to: its base URL
    (``base_url``) and how messages name it (``service``, see ``upstream.explain``)."""

    base_url: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    service: str | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class ChatterboxTTSService(TTSService):
    """Speaks each sentence with one ``/v1/audio/speech`` request."""

    Settings = ChatterboxSettings
    _settings: Settings

    def __init__(
        self,
        *,
        base_url: str,
        voice: str,
        client: httpx.AsyncClient,
        timeout: float = 120.0,
        model: str = "chatterbox",
        service: str = CHATTERBOX,
        expressions: bool = False,
        sound_tags: bool = False,
        **kwargs,
    ) -> None:
        settings = self.Settings(
            model=model,
            voice=voice,
            language=None,
            base_url=base_url.rstrip("/"),
            service=service,
        )
        kwargs.setdefault("push_start_frame", True)
        kwargs.setdefault("push_stop_frames", True)
        # The base class closes a reply's audio context after this long without new
        # audio, and drops what arrives later, including our error frames. A slow LLM
        # or TTS leaves gaps of several seconds between sentences, so the default
        # (3 s) is too short; outlast the request timeout instead.
        kwargs.setdefault("stop_frame_timeout_s", timeout + STOP_FRAME_MARGIN)
        super().__init__(settings=settings, **kwargs)
        self._client = client
        self._timeout = timeout
        # Whether actions such as *laughs* are sent as sound tags; may change mid-call.
        self.expressions = expressions
        # Whether tags in brackets are cleaned; may change mid-call.
        self.sound_tags = sound_tags
        # Sentences that failed since the last one that was spoken. Counted here
        # because Pipecat's own count of replies without audio only moves once a
        # reply's audio context times out, which is ``stop_frame_timeout_s`` later.
        self.failures_in_a_row = 0

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, SpeakNowFrame):
            await super(TTSService, self).process_frame(frame, direction)
            await self._speak_held_text()
            return
        await super().process_frame(frame, direction)

    async def _speak_held_text(self) -> None:
        """Speak what the sentence aggregator holds, as the end of a reply does
        (``TTSService._handle_llm_response_end``), without ending the reply."""
        remaining = await self._text_aggregator.flush()
        await self.stop_text_aggregation_metrics()
        if remaining:
            await self._handle_aggregated_text(self._aggregated_text_frame(remaining))

    def request_text(self, text: str) -> str:
        """What is sent to Chatterbox for a sentence; empty if it has nothing to say
        once the tags are cleaned."""
        if self.expressions:
            text = with_sound_tags(text)
        if self.sound_tags:
            text = clean_tags(text)
        return text

    async def synthesize(self, text: str) -> PcmAudio:
        """Fetch and parse the WAV for ``text``, as ``request_text`` has it.

        Raises ``UpstreamError`` if the request fails and ``WavError`` if the audio
        cannot be used.
        """
        text = self.request_text(text)
        url = f"{self._settings.base_url}{SPEECH_PATH}"
        body = {
            "model": self._settings.model,
            "input": text,
            "voice": self._settings.voice,
            "response_format": "wav",
        }
        # httpx timeouts apply per phase; asyncio.timeout bounds the whole request.
        # Each sentence has a connection of its own, closed once it is answered, so
        # none is left open to the voice server once the call is over.
        try:
            async with asyncio.timeout(self._timeout):
                response = await self._client.post(
                    url, json=body, timeout=self._timeout, headers=NO_KEEP_ALIVE
                )
        except TimeoutError as e:
            raise UpstreamError(f"timed out after {self._timeout:g}s", "timeout") from e
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timed out: {e!r}", "timeout") from e
        except httpx.HTTPError as e:
            raise UpstreamError(f"request failed: {e!r}", "unreachable") from e
        if not response.is_success:
            status, detail = response.status_code, error_detail(response)
            raise UpstreamError(f"HTTP {status}: {detail}", "status", status, detail)
        return parse_wav(response.content)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        if self.sound_tags and not self.request_text(text):
            # No request, but a moment of silence in place of its audio. Pipecat ends
            # a reply's audio when the last sentence yields audio, else only after
            # ``stop_frame_timeout_s``, so the turn would hang; and it keeps the text
            # of a reply that had no audio at all out of the history.
            logger.debug(f"{self}: nothing to say in {text!r} once the tags are cleaned")
            silence = bytes(2 * int(self.sample_rate * NOTHING_SECONDS))
            yield TTSAudioRawFrame(silence, self.sample_rate, 1, context_id=context_id)
            return
        # The error frames carry a message for the page; the details go to the log.
        # They have no exception attached, so Pipecat does not classify them as
        # permanent: one failed sentence does not write the service off.
        try:
            audio = await self.synthesize(text)
        except UpstreamError as e:
            self.failures_in_a_row += 1
            logger.warning(f"{self}: Chatterbox TTS failed: {e}")
            yield ErrorFrame(error=explain(e, self._settings.service, self._settings.voice))
            return
        except WavError as e:
            self.failures_in_a_row += 1
            logger.warning(f"{self}: Chatterbox TTS returned unusable audio: {e}")
            service = self._settings.service
            yield ErrorFrame(
                error=f"{service[0].upper()}{service[1:]} sent audio that could not be played."
            )
            return
        self.failures_in_a_row = 0

        await self.stop_ttfb_metrics()
        await self.start_tts_usage_metrics(text)
        seconds = len(audio.pcm) / 2 / audio.sample_rate
        logger.debug(f"{self}: got {seconds:.1f}s of audio at {audio.sample_rate} Hz")
        # Frames carry the server's rate; the base class resamples to the pipeline's.
        step = max(1, int(audio.sample_rate * CHUNK_SECONDS)) * 2
        for start in range(0, len(audio.pcm), step):
            yield TTSAudioRawFrame(
                audio.pcm[start : start + step],
                audio.sample_rate,
                1,
                context_id=context_id,
            )
