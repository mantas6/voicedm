"""Speech to text: Whisper, shared by all calls and loaded at start, and NVIDIA's
Parakeet TDT 0.6B v2 on CPU through onnx-asr, loaded on the first call that uses it.

Parakeet copes much better with background voices and a distant microphone, at about
the speed of Whisper ``small.en``; it is English only. Pipecat has no local Parakeet
service, so ``ParakeetSTTService`` is one, on the same segmented base as Pipecat's
Whisper service: voice detection cuts the user's speech into segments, each is
transcribed on its own.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_latency import WHISPER_TTFS_P99
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

from voicedm.config import DEFAULT_PARAKEET, Config
from voicedm.unheard import SegmentTranscribedFrame

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

SAMPLE_RATE = 16000  # what Silero, Whisper and Parakeet read

# The ONNX export of nvidia/parakeet-tdt-0.6b-v2 that onnx-asr reads, at a fixed
# revision, so every server runs the files measured here.
PARAKEET_MODEL = "nemo-parakeet-tdt-0.6b-v2"
PARAKEET_REPO = "istupakov/parakeet-tdt-0.6b-v2-onnx"
PARAKEET_REVISION = "0bbb45a3365852604aef28b538a8f066f4ccaa85"
# Download size of each build, for the page.
PARAKEET_SIZES = {"int8": "0.7 GB", "fp32": "2.5 GB"}


class ReportsSegments(SegmentedSTTService):
    """A segmented speech recogniser that tells when it has finished a segment, with
    words or without (``SegmentTranscribedFrame``, after the segment's transcription):
    the end of a turn without words waits for that (see ``unheard``)."""

    async def _push_segment_frames(self, audio: bytes) -> None:
        try:
            await super()._push_segment_frames(audio)
        except Exception:
            await self.push_frame(SegmentTranscribedFrame())
            raise
        await self.push_frame(SegmentTranscribedFrame())


class SharedWhisperSTTService(ReportsSegments, WhisperSTTService):
    """``WhisperSTTService`` that uses an already loaded model instead of loading one."""

    def __init__(self, *, whisper: WhisperModel, **kwargs) -> None:
        self._shared_model = whisper
        super().__init__(**kwargs)

    def _load(self) -> None:
        self._model = self._shared_model


def load_whisper(config: Config) -> WhisperModel:
    """Load the faster-whisper model on CPU (``int8``), downloading it on first use."""
    from faster_whisper import WhisperModel

    root = config.data_dir / "models"
    root.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading Whisper model {config.whisper_model}")
    return WhisperModel(
        config.whisper_model, device="cpu", compute_type="int8", download_root=str(root)
    )


def whisper_transcribe(model: WhisperModel, samples: np.ndarray) -> str:
    """Transcribe as Pipecat's Whisper service does: English, the model's defaults
    otherwise, and pieces Whisper itself takes for no speech left out."""
    pieces, _ = model.transcribe(samples, language="en")
    return " ".join(piece.text.strip() for piece in pieces if piece.no_speech_prob < 0.4)


def parakeet_files(variant: str) -> list[str]:
    """The files of the repository one build needs (the fp32 encoder keeps its
    weights in a separate ``.data`` file)."""
    suffix = "" if variant == "fp32" else f".{variant}"
    files = ["config.json", "vocab.txt", f"encoder-model{suffix}.onnx"]
    if variant == "fp32":
        files.append("encoder-model.onnx.data")
    return [*files, f"decoder_joint-model{suffix}.onnx"]


def parakeet_snapshot(config: Config, download: bool) -> Path:
    """The directory with the model files, in the Hugging Face cache layout under
    ``data_dir/models`` (next to Whisper's); downloaded first if ``download``.
    ``FileNotFoundError`` when they are not all there."""
    from huggingface_hub import snapshot_download

    root = config.data_dir / "models"
    root.mkdir(parents=True, exist_ok=True)
    files = parakeet_files(config.parakeet or DEFAULT_PARAKEET)
    path = Path(
        snapshot_download(
            PARAKEET_REPO,
            revision=PARAKEET_REVISION,
            cache_dir=str(root),
            allow_patterns=files,
            local_files_only=not download,
        )
    )
    # A snapshot of the other build has the same directory without these files.
    missing = [name for name in files if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"the Parakeet model has no {', '.join(missing)} in {path}")
    return path


def parakeet_downloaded(config: Config) -> bool:
    """Whether the model's files are already on disk."""
    try:
        parakeet_snapshot(config, download=False)
    except FileNotFoundError:
        return False
    except Exception:
        logger.opt(exception=True).debug("Looking for the Parakeet model failed")
        return False
    return True


def load_parakeet(config: Config) -> Any:
    """Load Parakeet on CPU, downloading it first if it is not on disk yet; blocking."""
    import onnx_asr

    started = time.monotonic()
    try:
        path = parakeet_snapshot(config, download=False)
    except FileNotFoundError:
        size = PARAKEET_SIZES.get(config.parakeet or "", "")
        logger.info(f"Downloading the Parakeet model ({config.parakeet}, {size})")
        path = parakeet_snapshot(config, download=True)
    quantization = None if config.parakeet == "fp32" else config.parakeet
    model = onnx_asr.load_model(PARAKEET_MODEL, path, quantization=quantization)
    # The first run sets onnxruntime up; do it now rather than on the user's words.
    model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    logger.info(f"Loaded Parakeet ({config.parakeet}) in {time.monotonic() - started:.1f}s")
    return model


def failure(error: Exception, limit: int = 200) -> str:
    """A short reason for a failed load: the error's first line, cut to ``limit``."""
    from huggingface_hub.errors import LocalEntryNotFoundError

    if isinstance(error, LocalEntryNotFoundError):
        # Not on disk, and downloading is switched off (HF_HUB_OFFLINE).
        return "its model is not downloaded, and downloads are switched off"
    lines = str(error).strip().splitlines()
    text = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
    return text if len(text) <= limit else text[: limit - 1] + "…"


class ParakeetLoader:
    """The one Parakeet model all calls share, loaded (and downloaded) on first use.

    Loading runs in a worker thread, so calls and the page go on meanwhile; calls
    that ask while it loads wait for the same load. A load that failed is tried again
    by the next call that asks.
    """

    def __init__(self, config: Config, load: Callable[[Config], Any] = load_parakeet) -> None:
        self.config = config
        self._load = load
        self._task: asyncio.Task | None = None

    @property
    def loaded(self) -> bool:
        task = self._task
        return bool(task and task.done() and not task.cancelled() and not task.exception())

    async def downloaded(self) -> bool:
        """Whether the model is loaded or at least on disk (else loading downloads it)."""
        return self.loaded or await asyncio.to_thread(parakeet_downloaded, self.config)

    async def get(self) -> Any:
        """The loaded model; raises what loading raised."""
        task = self._task
        if task is None or (task.done() and (task.cancelled() or task.exception())):
            task = self._task = asyncio.create_task(asyncio.to_thread(self._load, self.config))
        # One call giving up waiting does not stop the load for the others.
        return await asyncio.shield(task)


class ParakeetSTTService(ReportsSegments):
    """Parakeet speech to text for one call, with the model shared through a
    ``ParakeetLoader``.

    The model is loaded by ``prepare`` (the call's warm-up), or by the first segment
    to be transcribed, whichever comes first; segments wait for it in order. If it
    cannot be loaded, the call goes on with Whisper (``fallback``), and
    ``on_fallback`` gets a message for the page.

    Parakeet has no "no speech" filter of its own: a segment it hears nothing in
    gives an empty text, which is dropped.
    """

    def __init__(
        self,
        *,
        loader: ParakeetLoader,
        fallback: WhisperModel,
        on_fallback: Callable[[str], None] | None = None,
        **kwargs,
    ) -> None:
        settings = STTSettings(model=PARAKEET_MODEL, language=Language.EN)
        # How long the end of a turn waits for the transcript: what Pipecat assumes
        # for its Whisper service, so the turns end as they do with Whisper.
        kwargs.setdefault("ttfs_p99_latency", WHISPER_TTFS_P99)
        super().__init__(settings=settings, **kwargs)
        self._loader = loader
        self._fallback = fallback
        self._on_fallback = on_fallback
        self._model: Any = None
        self._lock = asyncio.Lock()
        # Which model this call transcribes with: Parakeet, or Whisper after a failure.
        self.engine = "parakeet"

    @property
    def wants_wav_segments(self) -> bool:
        """Segments as raw 16-bit PCM, which is turned into samples here."""
        return False

    @property
    def segment_sample_rate(self) -> int:
        return SAMPLE_RATE

    def can_generate_metrics(self) -> bool:
        return True

    async def prepare(self) -> None:
        """Have the model ready: loaded, downloaded first if need be, or else Whisper
        for the rest of the call."""
        async with self._lock:
            if self._model is not None or self.engine != "parakeet":
                return
            try:
                self._model = await self._loader.get()
            except Exception as e:
                # Expected without network, so without a traceback.
                reason = failure(e)
                logger.error(f"Parakeet could not be loaded ({reason}); this call uses Whisper")
                self.engine = "whisper"
                if self._on_fallback:
                    self._on_fallback(
                        "Parakeet speech recognition could not be loaded, so this call "
                        f"uses Whisper. ({reason})"
                    )

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: Language | None = None
    ) -> None:
        """For tracing, as Pipecat's own services do."""

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe one segment: raw 16-bit PCM at 16 kHz."""
        await self.prepare()
        await self.start_processing_metrics()
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        model = self._model
        if model is not None:
            text = await asyncio.to_thread(model.recognize, samples, sample_rate=SAMPLE_RATE)
        else:
            text = await asyncio.to_thread(whisper_transcribe, self._fallback, samples)
        await self.stop_processing_metrics()
        text = text.strip()
        if not text:
            logger.debug(f"{self}: no speech in a segment of {len(samples) / SAMPLE_RATE:.1f}s")
            return
        await self._handle_transcription(text, True, Language.EN)
        logger.debug(f"Transcription: [{text}]")
        yield TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN)
