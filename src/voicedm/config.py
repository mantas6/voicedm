"""Configuration from ``VOICEDM_*`` environment variables."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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

# The speech recognisers a session can pick (``stt_engine``), and the one of the first
# session; later sessions copy theirs. Whisper's model is loaded at start; Parakeet's
# on the first call that uses it.
WHISPER = "whisper"
PARAKEET = "parakeet"
STT_ENGINES = (WHISPER, PARAKEET)
DEFAULT_STT_ENGINE = WHISPER

# How long (seconds) the user may say nothing after the bot has spoken before the
# model is told so (see ``silence``); 0 is off, the default. Later sessions copy
# theirs.
SILENCE_TIMEOUTS = (0, 15, 30, 60, 120, 300)
DEFAULT_SILENCE_TIMEOUT = 0

# Whether a session's model reasons before it answers (``reasoning``): as the model
# does by default (nothing is asked, as before the setting), asked to (on) or not to
# (off), or, for an OpenRouter model that takes them, asked to with one of the effort
# levels OpenRouter knows (highest first). Which of these a model offers depends on
# the model (see ``openrouter.reasoning_choices``); an Ollama model offers the first
# three. Reasoning makes the spoken reply start later. Later sessions copy theirs.
REASONING_DEFAULT = "default"
REASONING_ON = "on"
REASONING_OFF = "off"
EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal")
REASONINGS = (REASONING_DEFAULT, REASONING_ON, REASONING_OFF, *EFFORTS)
DEFAULT_REASONING = REASONING_DEFAULT
# How messages name each value, as the page does.
REASONING_LABELS = {
    REASONING_DEFAULT: "Model default",
    REASONING_ON: "On",
    REASONING_OFF: "Off",
    "max": "Max",
    "xhigh": "Extra high",
    "high": "High",
    "medium": "Medium",
    "low": "Low",
    "minimal": "Minimal",
}
# Whether OpenRouter is asked to pick the provider that answers first (``fast_provider``,
# "Prefer the fastest provider"). Later sessions copy theirs.
DEFAULT_FAST_PROVIDER = True

# OpenRouter's API; ``VOICEDM_OPENROUTER_URL`` changes it for a stand-in in tests.
OPENROUTER_URL = "https://openrouter.ai/api/v1"
# The name the OpenRouter server is shown and stored under. No Ollama server may have
# it.
OPENROUTER_SERVER = "openrouter"
# ``VOICEDM_OLLAMA_URL`` set to this configures no Ollama server (OpenRouter only).
NO_OLLAMA = "off"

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


def parse_urls(value: str | Iterable[str]) -> tuple[str, ...]:
    """Ollama base URLs from a comma-separated list (or an iterable of them), in the
    given order, without trailing slashes, empty entries or repeats."""
    items = value.split(",") if isinstance(value, str) else value
    urls: list[str] = []
    for item in items:
        url = item.strip().rstrip("/")
        if url and url not in urls:
            urls.append(url)
    return tuple(urls)


def server_name(url: str) -> str:
    """The short name a server is shown and stored under: the host and port of its
    URL (``gpu.example.lan:11434``), without any user name or password in it. The
    name of the OpenRouter server is taken."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"VOICEDM_OLLAMA_URL: {url!r} is not an http:// or https:// URL")
    name = parts.netloc.rpartition("@")[2]
    if name == OPENROUTER_SERVER:
        raise ValueError(
            f"VOICEDM_OLLAMA_URL: an Ollama server cannot be called {OPENROUTER_SERVER!r}, "
            "which is the name of the OpenRouter server; use its address or another name"
        )
    return name


def server_names(urls: Iterable[str]) -> dict[str, str]:
    """Each server's name -> its URL, in the configured order. Two URLs with the same
    host and port would be indistinguishable to the user (and in stored sessions), so
    that is refused."""
    servers: dict[str, str] = {}
    for url in urls:
        name = server_name(url)
        if name in servers:
            raise ValueError(
                f"VOICEDM_OLLAMA_URL: {servers[name]} and {url} are both called {name!r}; "
                "each Ollama server needs its own host and port"
            )
        servers[name] = url
    return servers


class Secret:
    """A value that must not be shown: its ``repr`` and ``str`` hide it, so it stays
    out of the log, error messages and dumps of the configuration. ``reveal()``
    gives it to the one place that sends it."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret('…')"

    __str__ = __repr__

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Secret) and other._value == self._value

    def __hash__(self) -> int:
        return hash(self._value)

    def __reduce__(self):
        raise TypeError("a Secret is not to be pickled")


def truth(name: str, value: str | None, default: bool) -> bool:
    """A yes/no environment variable: true/false, yes/no, on/off or 1/0."""
    if value is None:
        return default
    lowered = value.lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"VOICEDM_{name} must be true or false, not {value!r}")


def read_key(env_key: str | None, key_file: str | None) -> Secret | None:
    """The OpenRouter API key from ``VOICEDM_OPENROUTER_API_KEY`` or from the file
    ``VOICEDM_OPENROUTER_API_KEY_FILE`` names, without white space around it; None
    when neither is set.

    Setting both is refused, as is a file that cannot be read or holds no key: the
    server does not start rather than run without the OpenRouter the owner meant to
    have. The messages name the file, never what is in it.
    """
    if env_key and key_file:
        raise ValueError(
            "VOICEDM_OPENROUTER_API_KEY and VOICEDM_OPENROUTER_API_KEY_FILE are both set; "
            "set only one (the file is better: the key then stays out of the environment)"
        )
    if key_file:
        try:
            text = Path(key_file).read_text(encoding="utf-8")
        except (OSError, UnicodeError) as e:
            reason = e.strerror if isinstance(e, OSError) and e.strerror else type(e).__name__
            raise ValueError(
                f"VOICEDM_OPENROUTER_API_KEY_FILE: cannot read {key_file}: {reason}"
            ) from None
        key = text.strip()
        if not key:
            raise ValueError(f"VOICEDM_OPENROUTER_API_KEY_FILE: {key_file} holds no key")
        if any(char.isspace() for char in key):
            raise ValueError(
                f"VOICEDM_OPENROUTER_API_KEY_FILE: {key_file} holds more than one word; "
                "it must hold the key alone"
            )
        return Secret(key)
    return Secret(env_key) if env_key else None


def parse_ids(value: str | Iterable[str]) -> tuple[str, ...]:
    """OpenRouter model ids from a comma-separated list (or an iterable of them), in
    the given order, without empty entries or repeats."""
    items = value.split(",") if isinstance(value, str) else value
    ids: list[str] = []
    for item in items:
        model = item.strip()
        if model and model not in ids:
            ids.append(model)
    return tuple(ids)


@dataclass(frozen=True)
class Config:
    host: str = "0.0.0.0"
    port: int = 8780
    data_dir: Path = Path("./data")
    # Ollama servers, in the configured order; a new session prefers the first. None
    # at all only with OpenRouter (``VOICEDM_OLLAMA_URL=off``).
    ollama_urls: tuple[str, ...] = ("http://localhost:11434",)
    chatterbox_url: str = "http://localhost:8004"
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
    # Sessions not used for this many days are deleted with their messages; 0 keeps
    # them all.
    session_max_age_days: int = 14
    # Loguru level for the service's log; DEBUG adds Pipecat's per-frame detail
    # (including conversation text).
    log_level: str = "INFO"
    # The OpenRouter API key; None leaves OpenRouter off. Never shown (``Secret``).
    openrouter_key: Secret | None = field(default=None, repr=False)
    openrouter_url: str = OPENROUTER_URL
    # Whether providers that may keep or train on requests may be used; off sends
    # ``provider.data_collection: "deny"`` with every request.
    openrouter_allow_data_collection: bool = False
    # Model ids saved for the model screen on the first start with a key.
    openrouter_models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        urls = parse_urls(self.ollama_urls)
        if not urls and self.openrouter_key is None:
            raise ValueError(
                "VOICEDM_OLLAMA_URL must name at least one Ollama server, unless an "
                "OpenRouter key is set (VOICEDM_OPENROUTER_API_KEY_FILE)"
            )
        server_names(urls)  # names must be unique
        object.__setattr__(self, "ollama_urls", urls)
        object.__setattr__(self, "openrouter_url", self.openrouter_url.rstrip("/"))
        object.__setattr__(self, "openrouter_models", parse_ids(self.openrouter_models))
        if self.openrouter_key is not None and not isinstance(self.openrouter_key, Secret):
            raise TypeError("openrouter_key must be a Secret")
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
    def ollama_servers(self) -> dict[str, str]:
        """Server name -> base URL, in the configured order."""
        return server_names(self.ollama_urls)

    @property
    def openrouter(self) -> bool:
        """Whether OpenRouter is configured (a key is set)."""
        return self.openrouter_key is not None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env

        def get(name: str) -> str | None:
            value = env.get(f"VOICEDM_{name}", "").strip()
            return value or None

        defaults = cls()
        ollama = get("OLLAMA_URL")
        max_age = int(get("SESSION_MAX_AGE_DAYS") or defaults.session_max_age_days)
        parakeet = (get("PARAKEET") or defaults.parakeet or "off").lower()
        if max_age < 0:
            raise ValueError("VOICEDM_SESSION_MAX_AGE_DAYS must be a number of days, or 0")
        return cls(
            host=get("HOST") or defaults.host,
            port=int(get("PORT") or defaults.port),
            data_dir=Path(get("DATA_DIR") or defaults.data_dir),
            ollama_urls=()
            if ollama and ollama.lower() == NO_OLLAMA
            else parse_urls(ollama or defaults.ollama_urls),
            chatterbox_url=(get("CHATTERBOX_URL") or defaults.chatterbox_url).rstrip("/"),
            whisper_model=get("WHISPER_MODEL") or defaults.whisper_model,
            parakeet=None if parakeet == "off" else parakeet,
            default_model=get("DEFAULT_MODEL"),
            default_voice=get("DEFAULT_VOICE"),
            stun_url=get("STUN_URL"),
            tts_timeout=float(get("TTS_TIMEOUT") or defaults.tts_timeout),
            summary_prompt=get("SUMMARY_PROMPT") or defaults.summary_prompt,
            summary_timeout=float(get("SUMMARY_TIMEOUT") or defaults.summary_timeout),
            session_max_age_days=max_age,
            log_level=(get("LOG_LEVEL") or defaults.log_level).upper(),
            openrouter_key=read_key(get("OPENROUTER_API_KEY"), get("OPENROUTER_API_KEY_FILE")),
            openrouter_url=get("OPENROUTER_URL") or defaults.openrouter_url,
            openrouter_allow_data_collection=truth(
                "OPENROUTER_ALLOW_DATA_COLLECTION",
                get("OPENROUTER_ALLOW_DATA_COLLECTION"),
                defaults.openrouter_allow_data_collection,
            ),
            openrouter_models=parse_ids(get("OPENROUTER_MODELS") or ""),
        )
