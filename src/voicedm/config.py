"""Configuration from ``VOICEDM_*`` environment variables."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

# The system prompt of the first session; later sessions copy theirs.
DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly voice assistant in a spoken conversation. Your replies are "
    "read aloud, so answer in plain conversational sentences: no markdown, lists, "
    "emoji or code. Keep answers short unless asked for detail."
)

# The context sizes (tokens) a session can ask Ollama to load its model with, and the
# size of the first session; later sessions copy theirs.
CONTEXT_SIZES = (4096, 8192, 16384, 32768, 65536, 131072)
DEFAULT_CONTEXT_SIZE = 4096
# The other choice: the largest context the session's model was made for, as its
# Ollama server reports it (see ``context``). Stored as this value, not as a number,
# so it follows the model: another model or server gives another number.
CONTEXT_MAX = -1
CONTEXT_CHOICES = (*CONTEXT_SIZES, CONTEXT_MAX)
# What Max uses when the model's largest context cannot be found (its server cannot
# be asked, or reports none): the smallest size, which every model takes and which
# fits wherever the model fits, rather than a guess at a larger one.
CONTEXT_FALLBACK = DEFAULT_CONTEXT_SIZE

# How long (seconds) Ollama keeps a session's model, and with it the cache of the
# conversation it has read, in memory after the last request (``keep_alive``); -1
# means for good. Re-reading a long conversation can take minutes without a GPU.
KEEP_ALIVES = (300, 1800, 7200, 28800, -1)
DEFAULT_KEEP_ALIVE = 7200

# How long (milliseconds) the user must be silent before voice detection ends a piece
# of speech (the VAD's ``stop_secs``), and the pause of the first session; later
# sessions copy theirs. Each piece is transcribed on its own, so a longer pause keeps
# a sentence with short breaks in it together, at the cost of answering later by the
# same time. 200 ms is Pipecat's default.
VAD_STOP_PAUSES = (200, 400, 600, 800, 1000)
DEFAULT_VAD_STOP_MS = 200

# How easily voice detection takes a sound for the user's speech (``vad_level``): each
# level is Silero's confidence, the least loudness (Pipecat's scale: 0 for -110 LUFS
# to 1 for -10 LUFS, over the last 0.4 s, smoothed) and the seconds a sound must last.
# "normal" is Pipecat's defaults, as every session had before the setting; the others
# ignore quieter, so more distant, voices. Measured (see docs/plan.md, Speech
# detection), a longer time missed short replies such as "yes" without keeping out
# anything else, so every level keeps 0.2 s. Later sessions copy theirs.
VAD_LEVELS = {
    "normal": {"confidence": 0.7, "min_volume": 0.6, "start_secs": 0.2},
    "lower": {"confidence": 0.8, "min_volume": 0.65, "start_secs": 0.2},
    "lowest": {"confidence": 0.85, "min_volume": 0.7, "start_secs": 0.2},
}
DEFAULT_VAD_LEVEL = "normal"

# The speech recognisers a session can pick (``stt_engine``), and the one of the first
# session; later sessions copy theirs. Whisper's model is loaded at start; Parakeet's
# on the first call that uses it.
WHISPER = "whisper"
PARAKEET = "parakeet"
STT_ENGINES = (WHISPER, PARAKEET)
DEFAULT_STT_ENGINE = WHISPER

# Whether a session's calls take noise out of the caller's audio on the server
# (``noise_filter``; RNNoise, see ``noise``) before speech is detected and recognised,
# and the setting of the first session; later sessions copy theirs.
DEFAULT_NOISE_FILTER = False

# How long (seconds) the user may say nothing after the bot has spoken before the
# model is told so (see ``silence``); 0 is off, the default. Later sessions copy
# theirs.
SILENCE_TIMEOUTS = (0, 15, 30, 60, 120, 300)
DEFAULT_SILENCE_TIMEOUT = 0

# Whether a session's model reasons before it answers (``reasoning``): as the model
# does by default (Ollama's ``think`` option is not sent, as before the setting), or
# asked to (on) or not to (off). Reasoning makes the spoken reply start later. Later
# sessions copy theirs.
REASONING_DEFAULT = "default"
REASONING_ON = "on"
REASONING_OFF = "off"
REASONINGS = (REASONING_DEFAULT, REASONING_ON, REASONING_OFF)
DEFAULT_REASONING = REASONING_DEFAULT

# The builds of the Parakeet model the server can run (``VOICEDM_PARAKEET``), and the
# default. On noisy test speech the full-precision build (2.5 GB, about 2.5 GB of
# memory once loaded) got about a sixth fewer words wrong than the quantised one
# (0.7 GB, about 1.2 GB of memory), which was only about a tenth faster.
PARAKEET_VARIANTS = ("fp32", "int8")
DEFAULT_PARAKEET = "fp32"

# Instructions for folding older messages into a session's summary (see memory.py).
DEFAULT_SUMMARY_PROMPT = (
    "You keep the memory of a spoken conversation between a user and an assistant. "
    "You get the summary so far and the next part of the conversation. Write one "
    "updated summary that merges both: facts about the user, names, numbers, "
    "preferences, decisions, promises and open questions, and what was talked about. "
    "Drop small talk and filler. Write plain third-person sentences, no lists or "
    "markdown, under 200 words. Reply with the summary only."
)

# How a session's summary is written (``compaction``; see memory.py): by a request of
# its own with the summary instructions and a transcript of the messages folded (the
# model reads all of it afresh), or by asking at the end of the call's own chat,
# whose start the server has read already. Later sessions copy theirs.
COMPACT_SEPARATE = "separate"
COMPACT_IN_CHAT = "chat"
COMPACTIONS = (COMPACT_SEPARATE, COMPACT_IN_CHAT)
DEFAULT_COMPACTION = COMPACT_SEPARATE
# How many of the newest messages a compaction keeps word for word
# (``compaction_keep``): -1 for about the newer half (automatic), else that many.
COMPACT_KEEP_AUTO = -1
COMPACTION_KEEPS = (COMPACT_KEEP_AUTO, 0, 2, 4, 6, 8, 10, 16, 20)
DEFAULT_COMPACTION_KEEP = COMPACT_KEEP_AUTO
# What the model is asked at the end of the chat for a summary in the chat
# (``compaction_prompt``; a session may have its own). Firm, as the model is in the
# middle of a conversation, in its role, and must write a summary instead of a reply.
DEFAULT_COMPACTION_PROMPT = (
    "[Not from the user] Pause the conversation here. This message comes from the "
    "system that keeps the memory of this conversation, not from the user, so do not "
    "answer it in your role and do not go on with the conversation. Instead, write a "
    "summary of the whole conversation so far, including the summary of the earlier "
    "conversation in your instructions if there is one, so that it can replace all of "
    "it: facts about the user, names, numbers, preferences, decisions, promises and "
    "open questions, and what was talked about. Keep to what was said and add nothing "
    "of your own. Drop small talk and filler. Write plain third-person sentences, no "
    "lists, headings or markdown, under 200 words. Reply with the summary only."
)
COMPACTION_PROMPT_LENGTH = 2000

# What the model is asked at the end of a call's chat for the session's name (see
# naming.py). Firm, as the model is in the middle of a conversation, in its role, and
# must write a title instead of a reply.
DEFAULT_TITLE_PROMPT = (
    "[Not from the user] Pause the conversation here. This message comes from the app "
    "that keeps the list of saved conversations, not from the user, so do not answer it "
    "in your role and do not go on with the conversation. Instead, give the whole "
    "conversation so far a short title for that list: three to six words that say what "
    "it is about, in the language of the conversation. Reply with the title only, as "
    "plain text, without quotes or a full stop."
)


# The environment variables that list the servers, and what each server is called in
# their error messages.
OLLAMA_URL_VAR = "VOICEDM_OLLAMA_URL"
CHATTERBOX_URL_VAR = "VOICEDM_CHATTERBOX_URL"
SERVER_KINDS = {OLLAMA_URL_VAR: "Ollama server", CHATTERBOX_URL_VAR: "Chatterbox server"}


def parse_urls(value: str | Iterable[str]) -> tuple[str, ...]:
    """Server base URLs (Ollama's or Chatterbox's) from a comma-separated list (or an
    iterable of them), in the given order, without trailing slashes, empty entries or
    repeats."""
    items = value.split(",") if isinstance(value, str) else value
    urls: list[str] = []
    for item in items:
        url = item.strip().rstrip("/")
        if url and url not in urls:
            urls.append(url)
    return tuple(urls)


def server_name(url: str, variable: str = OLLAMA_URL_VAR) -> str:
    """The short name a server is shown and stored under: the host and port of its
    URL (``gpu.example.lan:11434``), without any user name or password in it.
    ``variable`` is the setting the URL comes from, for the error message."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{variable}: {url!r} is not an http:// or https:// URL")
    return parts.netloc.rpartition("@")[2]


def server_names(urls: Iterable[str], variable: str = OLLAMA_URL_VAR) -> dict[str, str]:
    """Each server's name -> its URL, in the configured order. Two URLs with the same
    host and port would be indistinguishable to the user (and in stored sessions), so
    that is refused."""
    servers: dict[str, str] = {}
    for url in urls:
        name = server_name(url, variable)
        if name in servers:
            raise ValueError(
                f"{variable}: {servers[name]} and {url} are both called {name!r}; "
                f"each {SERVER_KINDS[variable]} needs its own host and port"
            )
        servers[name] = url
    return servers


def server_list(value: str | Iterable[str], variable: str) -> tuple[str, ...]:
    """The servers of ``variable`` (see ``parse_urls``), checked: at least one, each
    an http(s) URL with a name of its own."""
    urls = parse_urls(value)
    if not urls:
        raise ValueError(f"{variable} must name at least one {SERVER_KINDS[variable]}")
    server_names(urls, variable)  # names must be unique
    return urls


@dataclass(frozen=True)
class Config:
    host: str = "0.0.0.0"
    port: int = 8780
    data_dir: Path = Path("./data")
    # Ollama servers, in the configured order; a new session prefers the first.
    ollama_urls: tuple[str, ...] = ("http://localhost:11434",)
    # Chatterbox servers, in the configured order; the first is the default voice
    # server of a session.
    chatterbox_urls: tuple[str, ...] = ("http://localhost:8004",)
    whisper_model: str = "base.en"
    # The Parakeet build to offer (one of ``PARAKEET_VARIANTS``), or None for none.
    parakeet: str | None = DEFAULT_PARAKEET
    # None means "first installed model" / "first listed voice", resolved at runtime.
    default_model: str | None = None
    default_voice: str | None = None
    stun_url: str | None = None
    tts_timeout: float = 120.0
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT
    summary_timeout: float = 300.0
    # Whether a session without a name gets one from its model after a call.
    title_prompt: str = DEFAULT_TITLE_PROMPT
    # Sessions not used for this many days are deleted with their messages; 0 keeps
    # them all.
    session_max_age_days: int = 14
    # A session with at least this many messages (as the session list counts them:
    # silences and random messages left out) is never deleted for its age; 0 lets every
    # unused session go.
    session_keep_messages: int = 100
    # Whether the chat model may call the tools set in the page (Settings, Tools):
    # HTTP requests this server makes to the URLs they name (see ``tools``).
    tools: bool = True
    # Loguru level for the service's log; DEBUG adds Pipecat's per-frame detail
    # (including conversation text).
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ollama_urls", server_list(self.ollama_urls, OLLAMA_URL_VAR))
        object.__setattr__(
            self, "chatterbox_urls", server_list(self.chatterbox_urls, CHATTERBOX_URL_VAR)
        )
        if self.parakeet is not None and self.parakeet not in PARAKEET_VARIANTS:
            raise ValueError(
                f"VOICEDM_PARAKEET must be one of {', '.join(PARAKEET_VARIANTS)} or off, "
                f"not {self.parakeet!r}"
            )

    @property
    def stt_engines(self) -> tuple[str, ...]:
        """The speech recognisers this server can run: Whisper always, Parakeet unless
        it is switched off or its library is missing."""
        if self.parakeet is None or importlib.util.find_spec("onnx_asr") is None:
            return (WHISPER,)
        return STT_ENGINES

    @property
    def noise_filter(self) -> bool:
        """Whether this server can take noise out of the caller's audio: whether
        RNNoise's library is installed."""
        return importlib.util.find_spec("pyrnnoise") is not None

    @property
    def ollama_servers(self) -> dict[str, str]:
        """Server name -> base URL, in the configured order."""
        return server_names(self.ollama_urls)

    @property
    def chatterbox_servers(self) -> dict[str, str]:
        """Chatterbox server name -> base URL, in the configured order."""
        return server_names(self.chatterbox_urls, CHATTERBOX_URL_VAR)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env

        def get(name: str) -> str | None:
            value = env.get(f"VOICEDM_{name}", "").strip()
            return value or None

        defaults = cls()
        max_age = int(get("SESSION_MAX_AGE_DAYS") or defaults.session_max_age_days)
        keep_messages = int(get("SESSION_KEEP_MESSAGES") or defaults.session_keep_messages)
        parakeet = (get("PARAKEET") or defaults.parakeet or "off").lower()
        tools = (get("TOOLS") or "on").lower()
        if tools not in ("on", "off"):
            raise ValueError(f"VOICEDM_TOOLS must be on or off, not {tools!r}")
        if max_age < 0:
            raise ValueError("VOICEDM_SESSION_MAX_AGE_DAYS must be a number of days, or 0")
        if keep_messages < 0:
            raise ValueError("VOICEDM_SESSION_KEEP_MESSAGES must be a number of messages, or 0")
        return cls(
            host=get("HOST") or defaults.host,
            port=int(get("PORT") or defaults.port),
            data_dir=Path(get("DATA_DIR") or defaults.data_dir),
            ollama_urls=parse_urls(get("OLLAMA_URL") or defaults.ollama_urls),
            chatterbox_urls=parse_urls(get("CHATTERBOX_URL") or defaults.chatterbox_urls),
            whisper_model=get("WHISPER_MODEL") or defaults.whisper_model,
            parakeet=None if parakeet == "off" else parakeet,
            default_model=get("DEFAULT_MODEL"),
            default_voice=get("DEFAULT_VOICE"),
            stun_url=get("STUN_URL"),
            tts_timeout=float(get("TTS_TIMEOUT") or defaults.tts_timeout),
            summary_prompt=get("SUMMARY_PROMPT") or defaults.summary_prompt,
            summary_timeout=float(get("SUMMARY_TIMEOUT") or defaults.summary_timeout),
            title_prompt=get("TITLE_PROMPT") or defaults.title_prompt,
            session_max_age_days=max_age,
            session_keep_messages=keep_messages,
            tools=tools == "on",
            log_level=(get("LOG_LEVEL") or defaults.log_level).upper(),
        )
