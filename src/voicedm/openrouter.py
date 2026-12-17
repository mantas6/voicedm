"""OpenRouter: one more LLM server, named ``openrouter``, present while a key is stored.

OpenRouter passes each request on to one of many providers of many models. Its
chat API is OpenAI's (``/chat/completions``), streamed as server-sent events; its
model list (``/models``) is public. What voicedm uses of it:

- **The catalogue**: the public model list, cut to the models that can chat and write
  text, with only what the page shows (``ModelInfo``). It is fetched when someone
  asks for it (the catalogue view, a check of a model, a call that needs a model's
  details) and kept for an hour; a failed fetch keeps the old copy, marked stale.
  Nothing fetches it on a timer or at startup.
- **The saved models**: the owner's short list for the model screen, kept in the
  database with the details the screen needs (``SavedModels``), so it works without
  the catalogue. They are this server's models in ``/api/models``.
- **Chat**: replies streamed, summaries not. Every request asks providers not to keep
  the conversation (``provider.data_collection: "deny"``) unless the owner allows it,
  may ask for the provider that answers first (``provider.sort: "latency"``), and
  sends the session's reasoning setting (``reasoning_field``). No ``max_tokens``:
  reasoning counts against it, and a reply cut there is billed all the same.

- **The key**: pasted into the page, checked with one request (``key_status``) and
  kept in a file of its own in the data directory, readable only by the service user
  (``KeyFile``), not in the database. Storing or removing it makes the ``openrouter``
  server come or go at once (``OpenRouterBackend.set_key``).

The key goes only into the requests that need it, and nothing here logs or shows it
(see ``config.Secret``); error text OpenRouter sends back is cleaned of it too.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

import httpx
from loguru import logger

from voicedm.config import (
    EFFORTS,
    OPENROUTER_SERVER,
    OPENROUTER_URL,
    REASONING_DEFAULT,
    REASONING_OFF,
    REASONING_ON,
    Secret,
)
from voicedm.upstream import (
    LIST_TIMEOUT,
    OPENROUTER,
    ChatPiece,
    LLMBackend,
    Think,
    UpstreamError,
    Usage,
)

# Keep the catalogue this long (seconds) before fetching it again when asked for it.
CATALOGUE_TTL = 3600.0
# After a failed fetch, ask again only this much later (seconds), unless someone asks
# for a fresh copy: a call that wants a model's details must not wait for an
# OpenRouter that is down on every turn.
CATALOGUE_RETRY = 60.0
# Seconds to wait for each piece of a streamed reply. OpenRouter sends a comment
# every few seconds while a slow model has not started, so a long silence means the
# connection is gone.
CHAT_TIMEOUT = httpx.Timeout(180.0, connect=10.0)
KEY_TIMEOUT = 10.0
# Where a model can be used for a chat, in the model list's ``endpoints``.
CHAT_ENDPOINT = "/api/v1/chat/completions"
# The think value a side request (a summary) sends: the least reasoning the model
# allows, worked out from its details when the request is made (see
# ``reasoning_field``).
CHEAPEST = "cheapest"
# Effort levels OpenRouter knows, highest first, with ``none`` (off) at the end.
ALL_EFFORTS = (*EFFORTS, "none")
# The file in the data directory that holds the key.
KEY_FILE = "openrouter-key"
# Longer than any key could be (OpenRouter's are about 75 characters).
MAX_KEY_LENGTH = 500
# The last characters of the key the page is shown, to tell keys apart.
HINT_LENGTH = 4
# A key shorter than this gets no hint: four characters would be too much of it.
HINT_FROM = 16


# -- the key --


def clean_key(text: str) -> Secret:
    """A key as pasted, without white space around it. A value that cannot be a key
    is refused with a message for the page (``ValueError``); no prefix is asked for,
    should OpenRouter's keys ever change."""
    key = text.strip()
    if not key:
        raise ValueError("Paste an OpenRouter key.")
    if len(key) > MAX_KEY_LENGTH:
        raise ValueError("That is too long to be an OpenRouter key.")
    if any(char.isspace() for char in key):
        raise ValueError("An OpenRouter key has no spaces in it; paste the key alone.")
    if not key.isascii() or not key.isprintable():
        raise ValueError("That is not an OpenRouter key: it has characters a key does not have.")
    return Secret(key)


def key_hint(key: Secret | None) -> str | None:
    """What the page shows of a stored key: its last four characters."""
    if key is None:
        return None
    value = key.reveal()
    return f"…{value[-HINT_LENGTH:]}" if len(value) >= HINT_FROM else "…"


class KeyFile:
    """The stored key: a file of its own, readable and writable only by the service
    user (mode 0600), written whole or not at all (a new file renamed over the old)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def in_dir(cls, data_dir: Path) -> KeyFile:
        return cls(data_dir / KEY_FILE)

    def load(self) -> Secret | None:
        """The stored key; None when there is none. A file that cannot be read or
        does not hold a key leaves OpenRouter off, with a warning that never quotes
        it. A file others may read is made private."""
        try:
            mode = self.path.stat().st_mode & 0o777
            if mode & 0o077:
                os.chmod(self.path, 0o600)
                logger.warning(f"{self.path} could be read by others; it is private now")
            text = self.path.read_text(encoding="ascii")
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as e:
            reason = e.strerror if isinstance(e, OSError) and e.strerror else type(e).__name__
            logger.warning(f"Cannot read the OpenRouter key in {self.path}: {reason}")
            return None
        try:
            return clean_key(text)
        except ValueError:
            logger.warning(f"{self.path} does not hold an OpenRouter key; OpenRouter stays off")
            return None

    def store(self, key: Secret) -> None:
        """Write ``key``, replacing any stored one. Raises ``OSError``."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{secrets.token_hex(6)}")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.fchmod(fd, 0o600)  # whatever the umask
            os.write(fd, key.reveal().encode("ascii") + b"\n")
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            temporary.unlink(missing_ok=True)
            raise
        os.close(fd)
        try:
            os.replace(temporary, self.path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        directory = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def remove(self) -> bool:
        """Delete the stored key. False if there was none. Raises ``OSError``."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        return True


# -- the models --


def per_million(price: Any) -> float | None:
    """A price per token as OpenRouter writes it ("0.0000015") as USD per million
    tokens (1.5); None when unknown, unreadable or variable (a router's "-1")."""
    if not isinstance(price, str | int | float) or isinstance(price, bool):
        return None
    try:
        value = Decimal(str(price))
    except InvalidOperation:
        return None
    if not value.is_finite() or value < 0:
        return None
    return float(value * 1_000_000)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """What voicedm keeps of an OpenRouter model: its ``id``, display ``name``, the
    tokens of context it takes (``context_length``), its prices per token as
    OpenRouter writes them, its ``reasoning`` object (None: it does not reason) and
    when OpenRouter added it (``created``, Unix seconds). A model saved before its
    details were known has only its id (``known`` false)."""

    id: str
    name: str
    context_length: int | None = None
    prompt_price: str | None = None
    completion_price: str | None = None
    reasoning: dict[str, Any] | None = None
    created: int | None = None
    known: bool = True

    @classmethod
    def unknown(cls, model: str) -> ModelInfo:
        return cls(id=model, name=model, known=False)

    @classmethod
    def from_listing(cls, entry: Any) -> ModelInfo | None:
        """A model of the public model list, or None for one that cannot be used for
        a chat (batch only) or writes anything but text (images, audio, video: a
        music or picture model, or a router that may pick one), and for an entry
        without an id."""
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            return None
        endpoints = entry.get("endpoints")
        if not isinstance(endpoints, list) or CHAT_ENDPOINT not in endpoints:
            return None
        architecture = entry.get("architecture")
        outputs = architecture.get("output_modalities") if isinstance(architecture, dict) else None
        if outputs != ["text"]:
            return None
        pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
        reasoning = entry.get("reasoning")
        return cls(
            id=entry["id"],
            name=_text(entry.get("name")) or entry["id"],
            context_length=_count(entry.get("context_length")),
            prompt_price=_price(pricing.get("prompt")),
            completion_price=_price(pricing.get("completion")),
            reasoning=_reasoning(reasoning) if isinstance(reasoning, dict) else None,
            created=_count(entry.get("created")),
        )

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> ModelInfo:
        """A saved model as the database keeps it (see ``SavedModels``)."""
        reasoning = None
        if row.get("reasoning"):
            try:
                loaded = json.loads(row["reasoning"])
                reasoning = _reasoning(loaded) if isinstance(loaded, dict) else None
            except ValueError:
                reasoning = None
        return cls(
            id=row["id"],
            name=row.get("name") or row["id"],
            context_length=row.get("context_length"),
            prompt_price=row.get("prompt_price"),
            completion_price=row.get("completion_price"),
            reasoning=reasoning,
            created=row.get("created"),
            known=row.get("context_length") is not None,
        )

    def row(self) -> dict[str, Any]:
        """The model's details as the database keeps them."""
        return {
            "id": self.id,
            "name": self.name,
            "context_length": self.context_length,
            "prompt_price": self.prompt_price,
            "completion_price": self.completion_price,
            "reasoning": None if self.reasoning is None else json.dumps(self.reasoning),
            "created": self.created,
        }

    @property
    def free(self) -> bool:
        return self.prompt_price == "0" and self.completion_price == "0"

    def describe(self) -> dict[str, Any]:
        """What the page is told of the model (see ``docs/plan.md``, Endpoints)."""
        provider = self.id.lstrip("~").split("/", 1)[0] if "/" in self.id else None
        return {
            "id": self.id,
            "name": self.name,
            "provider": provider,
            "context_length": self.context_length,
            "prompt_price": per_million(self.prompt_price),
            "completion_price": per_million(self.completion_price),
            "free": self.free,
            "created": self.created,
            "reasoning": reasoning_summary(self.reasoning),
            "reasoning_choices": list(reasoning_choices(self.reasoning, known=self.known)),
            "reasoning_default": reasoning_default(self.reasoning),
        }


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _price(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int | float) and not isinstance(value, bool):
        return str(value)
    return None


def _reasoning(value: dict[str, Any]) -> dict[str, Any]:
    """The parts of a model's ``reasoning`` object voicedm uses. ``supported_efforts``
    is kept only when the object has it: left out, the model takes no levels; null,
    it takes every level."""
    kept: dict[str, Any] = {"mandatory": value.get("mandatory") is True}
    if "supported_efforts" in value:
        efforts = value["supported_efforts"]
        kept["supported_efforts"] = (
            None
            if efforts is None
            else [e for e in efforts if isinstance(e, str) and e in ALL_EFFORTS]
            if isinstance(efforts, list)
            else []
        )
    if isinstance(value.get("default_effort"), str):
        kept["default_effort"] = value["default_effort"]
    if isinstance(value.get("default_enabled"), bool):
        kept["default_enabled"] = value["default_enabled"]
    return kept


# -- reasoning --


def efforts_of(reasoning: dict[str, Any] | None) -> list[str] | None:
    """The effort levels a model takes, highest first, ``none`` included if listed;
    None when it takes no levels (it does not reason, or reasons without them)."""
    if reasoning is None or "supported_efforts" not in reasoning:
        return None
    efforts = reasoning["supported_efforts"]
    return list(ALL_EFFORTS) if efforts is None else list(efforts)


def reasoning_choices(reasoning: dict[str, Any] | None, *, known: bool = True) -> tuple[str, ...]:
    """The values of the Reasoning setting a model offers, in the order the page
    lists them: "default" (the model's own), each level it takes except ``none``,
    "on" for a model that reasons without levels, and "off" unless it always reasons.
    A model that does not reason offers only "default". A model whose details are not
    known offers everything: nothing can be checked."""
    if not known:
        return (REASONING_DEFAULT, *EFFORTS, REASONING_ON, REASONING_OFF)
    if reasoning is None:
        return (REASONING_DEFAULT,)
    choices = [REASONING_DEFAULT]
    efforts = efforts_of(reasoning)
    if efforts is None:
        choices.append(REASONING_ON)
    else:
        choices.extend(e for e in efforts if e != "none")
    if not reasoning.get("mandatory"):
        choices.append(REASONING_OFF)
    return tuple(choices)


def reasoning_default(reasoning: dict[str, Any] | None) -> str | None:
    """What "Model default" means for a model, for the brackets after it: its
    default level, "off" when it does not reason unless asked, "on" when it always
    reasons and has no levels; None when it does not say (or does not reason)."""
    if reasoning is None:
        return None
    if reasoning.get("default_enabled") is False:
        return REASONING_OFF
    effort = reasoning.get("default_effort")
    if effort == "none":
        return REASONING_OFF
    if effort:
        return effort
    if reasoning.get("mandatory") or reasoning.get("default_enabled"):
        return REASONING_ON
    return None


def reasoning_summary(reasoning: dict[str, Any] | None) -> dict[str, Any] | None:
    """A model's reasoning as the page gets it: the levels it takes (without
    ``none``; empty when it reasons without levels), its default level, whether it
    reasons when nothing is asked (null: it does not say) and whether it always does."""
    if reasoning is None:
        return None
    return {
        "efforts": [e for e in efforts_of(reasoning) or [] if e != "none"],
        "default_effort": reasoning.get("default_effort"),
        "default_enabled": reasoning.get("default_enabled"),
        "mandatory": bool(reasoning.get("mandatory")),
    }


def think_option(reasoning: str, *, side: bool = False) -> Think:
    """The think value of a session's ``reasoning`` setting for OpenRouter: None
    (nothing sent) for the model's default, True for on, False for off, the level
    for a level. A side request (a summary) asks for the least reasoning the model
    allows, whatever the setting (``CHEAPEST``): it is never spoken, and reasoning
    is billed."""
    if side:
        return CHEAPEST
    if reasoning == REASONING_DEFAULT:
        return None
    if reasoning == REASONING_ON:
        return True
    if reasoning == REASONING_OFF:
        return False
    return reasoning if reasoning in EFFORTS else None


def reasoning_field(think: Think, info: ModelInfo | None) -> dict[str, Any] | None:
    """The request's ``reasoning`` for a think value (see ``think_option``) and what
    is known of the model; None sends none.

    Off is ``effort: "none"`` where the model lists ``none``, else ``enabled: false``
    (also for a model whose details are not known). The least reasoning is off for
    a model that may be turned off, else its lowest level, else nothing.
    """
    reasoning = info.reasoning if info is not None and info.known else None
    efforts = efforts_of(reasoning)
    if think is None:
        return None
    if think is True:
        return {"enabled": True}
    if think is False:
        return {"effort": "none"} if efforts and "none" in efforts else {"enabled": False}
    if think == CHEAPEST:
        if reasoning is None:
            return None
        if not reasoning.get("mandatory"):
            return reasoning_field(False, info)
        levels = [e for e in efforts or [] if e != "none"]
        return {"effort": levels[-1]} if levels else None
    return {"effort": think} if think in EFFORTS else None


# -- saved models --


class SavedModels(Protocol):
    """Where the saved models are kept (the database; see ``storage.Storage``)."""

    async def saved_models(self) -> list[dict[str, Any]]:
        """The saved models, in the order they were saved, as ``ModelInfo.row``
        gives them plus ``offered`` (whether the catalogue last read lists it; None
        before it was read)."""
        ...

    async def refresh_saved_models(self, models: dict[str, dict[str, Any]]) -> None:
        """Bring the saved models up to date with a catalogue just read (id -> row):
        the details of each one it lists, and ``offered`` for all."""
        ...


class MemorySaved:
    """Saved models kept in memory only (tests, and a server without a database)."""

    def __init__(self, models: Iterable[ModelInfo] = ()) -> None:
        self.rows: dict[str, dict[str, Any]] = {m.id: {**m.row(), "offered": None} for m in models}

    async def saved_models(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.rows.values()]

    async def refresh_saved_models(self, models: dict[str, dict[str, Any]]) -> None:
        for model, row in self.rows.items():
            if model in models:
                row.update(models[model])
            row["offered"] = model in models


# -- the catalogue --


@dataclass
class Catalogue:
    """The catalogue as last read: the models by id, in OpenRouter's order, when it
    was fetched (Unix seconds), and, after a failed fetch since, why (``error``),
    which makes it ``stale``."""

    models: dict[str, ModelInfo]
    fetched_at: float
    error: str | None = None

    @property
    def stale(self) -> bool:
        return self.error is not None or time.time() - self.fetched_at >= CATALOGUE_TTL

    @property
    def fetched(self) -> str:
        return datetime.fromtimestamp(self.fetched_at, UTC).isoformat(timespec="seconds")


def parse_catalogue(body: Any) -> dict[str, ModelInfo]:
    """The models of a ``/models`` answer that can be used for a chat, by id."""
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise UpstreamError("unexpected /models answer: no list of models")
    models: dict[str, ModelInfo] = {}
    for entry in body["data"]:
        info = ModelInfo.from_listing(entry)
        if info is not None:
            models.setdefault(info.id, info)
    return models


# -- errors --


@dataclass(frozen=True, slots=True)
class Problem:
    """What OpenRouter said went wrong: its ``code`` (an HTTP status, also inside a
    stream), ``message``, and from its ``metadata`` the typed ``error_type``, the
    ``limit_source`` of a spending limit and the ``failed_routing_step`` of a request
    no provider took. Nothing else of the answer is kept: it can hold the account's
    user id."""

    code: int | None
    message: str
    error_type: str | None = None
    limit_source: str | None = None
    routing_step: str | None = None

    def meta(self) -> dict[str, str | None]:
        return {
            "error_type": self.error_type,
            "limit_source": self.limit_source,
            "routing_step": self.routing_step,
        }


def problem(error: Any) -> Problem:
    """An ``error`` object of an OpenRouter answer (``{"code", "message",
    "metadata"}``), however much of it there is."""
    if isinstance(error, str):
        return Problem(None, error)
    if not isinstance(error, dict):
        return Problem(None, "")
    code = error.get("code")
    if isinstance(code, str) and code.isdigit():
        code = int(code)
    metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    return Problem(
        code if isinstance(code, int) and not isinstance(code, bool) else None,
        error.get("message") if isinstance(error.get("message"), str) else "",
        _text(metadata.get("error_type")),
        _text(metadata.get("limit_source")),
        _text(metadata.get("failed_routing_step")),
    )


# The error types of a provider or filter declining a request.
REFUSALS = ("content_policy_violation", "refusal")
# A request no provider takes without keeping it is refused with HTTP 404, "No
# endpoints found matching your data policy (...)", and the routing step that left no
# provider in its metadata.
DATA_POLICY_STEP = "Filter by Data Policy"


def explain_openrouter(error: UpstreamError, what: str = "", *, deny: bool = True) -> str:
    """A message for the page about a failed request to OpenRouter (see ``explain``).
    ``what`` names the model; ``deny`` says whether the request asked for providers
    that keep nothing."""
    status, detail = error.status, error.detail
    error_type = error.meta.get("error_type")
    name = f"“{what}”" if what else "this model"
    if error.kind == "unreachable":
        return "Cannot reach OpenRouter."
    if error.kind == "timeout":
        return "OpenRouter did not answer in time."
    if error.kind == "cut":
        return "OpenRouter stopped answering before the reply was complete."
    if error.kind == "nokey":
        if what:
            return (
                f"“{what}” is an OpenRouter model, and no OpenRouter key is stored. Add "
                "one in Settings, or pick another model."
            )
        return "No OpenRouter key is stored. Add one in Settings."
    if error.kind == "empty":
        return "No OpenRouter models are saved. Save one from the OpenRouter catalogue."
    if error.kind == "invalid":
        return "OpenRouter sent an answer that could not be used."
    reason = f": {detail}" if detail else "."
    lowered = detail.lower()
    if status == 401 or error_type == "authentication":
        return "OpenRouter does not accept the stored key. Add a working key in Settings."
    if status == 402 or error_type == "payment_required":
        return "The OpenRouter account is out of credits."
    if status == 403 and error.meta.get("limit_source"):
        return "The OpenRouter key has reached its spending limit."
    if status == 403 and error_type in REFUSALS:
        return f"The provider refused the request{reason}"
    if status == 429 or error_type == "rate_limit_exceeded":
        return (
            "OpenRouter is limiting requests; try again in a moment. Free models allow "
            "only a few requests a minute and a day."
        )
    if (
        status == 404
        and deny
        and (error.meta.get("routing_step") == DATA_POLICY_STEP or "data policy" in lowered)
    ):
        return (
            f"No provider of {name} takes requests without keeping them, so it cannot "
            "be used here. Pick another model in Settings."
        )
    if status == 400 and "not a valid model id" in lowered:
        return f"OpenRouter does not know the model {name}. Pick another in Settings."
    if status == 404:
        return f"OpenRouter has no provider for {name} now{reason}"
    if status == 403:
        return f"OpenRouter refused the request{reason}"
    if error.kind == "status" and status is not None and status < 500 and status != 408:
        return f"OpenRouter returned an error (HTTP {status}){reason}"
    return f"OpenRouter reported an error{reason}"


# -- the backend --


@dataclass
class StreamEnd:
    """What the end of a streamed reply said: why the model stopped, which provider
    answered, and the usage."""

    finish: str | None = None
    provider: str | None = None
    usage: dict[str, Any] | None = None
    done: bool = False


async def sse_events(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    """The data of each server-sent event, from the lines of a stream: ``data:``
    lines up to a blank line make one event (joined by line breaks); comment lines
    (``: OPENROUTER PROCESSING``) and other fields are skipped. Data still open at
    the end of the stream counts as an event."""
    data: list[str] = []
    async for line in lines:
        if not line:
            if data:
                yield "\n".join(data)
                data = []
            continue
        if line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        if name == "data":
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


def usage_of(end: StreamEnd, model: str) -> Usage | None:
    """The token counts and cost of a finished request, with a line for the log."""
    usage = end.usage
    if not isinstance(usage, dict):
        return None
    prompt = _count(usage.get("prompt_tokens")) or 0
    reply = _count(usage.get("completion_tokens")) or 0
    reply_details = usage.get("completion_tokens_details")
    prompt_details = usage.get("prompt_tokens_details")
    reasoning = (
        _count(reply_details.get("reasoning_tokens")) if isinstance(reply_details, dict) else None
    )
    cached = (
        _count(prompt_details.get("cached_tokens")) if isinstance(prompt_details, dict) else None
    )
    cost = usage.get("cost")
    cost = float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) else None
    parts = [
        f"{prompt} prompt tokens" + (f" ({cached} cached)" if cached is not None else ""),
        f"{reply} reply tokens"
        + (f" ({reasoning} of them reasoning)" if reasoning is not None else ""),
        f"cost {cost:.6f} credits" if cost is not None else "cost not reported",
        f"from {end.provider or 'an unnamed provider'}",
    ]
    if end.finish and end.finish != "stop":
        parts.append(f"finished: {end.finish}")
    return Usage(prompt, reply, ", ".join(parts), cost=cost, reasoning_tokens=reasoning)


class OpenRouterBackend(LLMBackend):
    """OpenRouter, through its OpenAI-style chat API. It has none of the optional
    capabilities: there is nothing to load, unload or keep loaded, and its health is
    not polled (nothing goes to OpenRouter by itself)."""

    kind = "openrouter"

    def __init__(
        self,
        client: httpx.AsyncClient,
        key: Secret | None = None,
        url: str = OPENROUTER_URL,
        *,
        allow_data_collection: bool = False,
        saved: SavedModels | None = None,
        name: str = OPENROUTER_SERVER,
    ) -> None:
        super().__init__(name, client)
        self._key: Secret | None = None
        self.set_key(key)
        self.url = url.rstrip("/")
        self.allow_data_collection = allow_data_collection
        self.saved: SavedModels = saved if saved is not None else MemorySaved()
        self._catalogue: Catalogue | None = None
        self._failed_at: float | None = None
        self._failure: UpstreamError | None = None
        self._fetching = asyncio.Lock()

    def service(self, alone: bool) -> str:
        return OPENROUTER

    @property
    def label(self) -> str:
        return OPENROUTER

    @property
    def present(self) -> bool:
        """Whether a key is stored: without one, OpenRouter is not offered."""
        return self._key is not None

    @property
    def key(self) -> Secret | None:
        return self._key

    def set_key(self, key: Secret | None) -> None:
        """Use ``key`` from the next request on (None: no key, no OpenRouter)."""
        if key is not None and not isinstance(key, Secret):
            raise TypeError("the OpenRouter key must be a Secret")
        self._key = key

    def _auth(self, key: Secret | None = None) -> dict[str, str]:
        key = key or self._key
        if key is None:
            raise UpstreamError("no OpenRouter key is stored", "nokey")
        return {"Authorization": f"Bearer {key.reveal()}"}

    def _clean(self, text: str, key: Secret | None = None) -> str:
        """``text`` without the key, should an answer ever repeat it."""
        for secret in (key, self._key):
            if secret is not None and secret.reveal():
                text = text.replace(secret.reveal(), "[key]")
        return text

    # -- errors --

    def _status_error(
        self, method: str, url: str, response: httpx.Response, key: Secret | None = None
    ) -> UpstreamError:
        """The ``UpstreamError`` of an error answer (``{"error": {...}}``)."""
        try:
            found = problem(response.json().get("error"))
        except (ValueError, AttributeError):
            found = Problem(None, response.text[:200].strip())
        detail = self._clean(found.message, key)[:300]
        return UpstreamError(
            f"{method} {url}: HTTP {response.status_code}: {detail}",
            "status",
            response.status_code,
            detail,
            meta=found.meta(),
        )

    def _reported_error(self, url: str, error: Any) -> UpstreamError:
        """The ``UpstreamError`` of an error inside an answer: the HTTP status was 200,
        and the error's own code says what went wrong."""
        found = problem(error)
        detail = self._clean(found.message)[:300] or "the provider failed"
        return UpstreamError(
            f"POST {url}: error in the answer: {found.code}: {detail}",
            "error",
            found.code,
            detail,
            meta=found.meta(),
        )

    def _transport_error(
        self, method: str, url: str, e: Exception, key: Secret | None = None
    ) -> UpstreamError:
        if isinstance(e, httpx.HTTPStatusError):
            return self._status_error(method, url, e.response, key)
        kind = "timeout" if isinstance(e, httpx.TimeoutException | TimeoutError) else "unreachable"
        return UpstreamError(f"{method} {url}: {self._clean(repr(e), key)}", kind)

    async def _get(self, path: str, *, auth: bool, key: Secret | None = None) -> Any:
        """GET a JSON answer (the model list, the key); ``auth`` sends the key (or
        ``key``, one not stored yet)."""
        url = f"{self.url}{path}"
        headers = self._auth(key) if auth else {}
        try:
            async with asyncio.timeout(KEY_TIMEOUT if auth else LIST_TIMEOUT):
                response = await self.client.get(url, headers=headers, timeout=LIST_TIMEOUT)
        except (httpx.HTTPError, TimeoutError) as e:
            raise self._transport_error("GET", url, e, key) from None
        if response.is_error:
            raise self._status_error("GET", url, response, key)
        try:
            return response.json()
        except ValueError:
            raise UpstreamError(f"GET {url}: the answer is not JSON") from None

    # -- the catalogue --

    async def catalogue(self, *, fresh: bool = False) -> Catalogue:
        """The catalogue, fetched when there is no copy or it is an hour old, or with
        ``fresh``. One fetch at a time. A failed fetch keeps the old copy, with the
        reason in its ``error``; without a copy it is an ``UpstreamError``. After a
        failure the next fetch waits ``CATALOGUE_RETRY`` seconds, unless ``fresh``."""
        async with self._fetching:
            current = self._catalogue
            if current is not None and not fresh and not current.stale:
                return current
            failed_at = self._failed_at
            if (
                not fresh
                and failed_at is not None
                and time.monotonic() - failed_at < CATALOGUE_RETRY
            ):
                if current is not None:
                    return current
                assert self._failure is not None
                raise self._failure
            try:
                models = parse_catalogue(await self._get("/models", auth=False))
            except UpstreamError as e:
                logger.warning(f"Reading the OpenRouter catalogue failed: {e}")
                self._failed_at, self._failure = time.monotonic(), e
                if current is None:
                    raise
                current.error = explain_openrouter(e)
                return current
            self._failed_at = self._failure = None
            self._catalogue = Catalogue(models, time.time())
            logger.info(f"Read the OpenRouter catalogue: {len(models)} models that can chat")
        try:
            await self.saved.refresh_saved_models({m: info.row() for m, info in models.items()})
        except Exception:
            logger.exception("Updating the saved OpenRouter models failed")
        return self._catalogue

    @property
    def cached(self) -> Catalogue | None:
        """The catalogue as last read, without fetching it."""
        return self._catalogue

    async def saved_infos(self) -> list[tuple[ModelInfo, bool | None]]:
        """The saved models with whether the catalogue last read lists them."""
        return [
            (ModelInfo.from_row(row), row.get("offered")) for row in await self.saved.saved_models()
        ]

    async def model_info(self, model: str, *, fetch: bool = False) -> ModelInfo | None:
        """What is known of ``model``: from the catalogue in hand, else from the saved
        models, else (with ``fetch``) from the catalogue fetched now. None if it is
        not known (or the catalogue cannot be had)."""
        if self._catalogue is not None and model in self._catalogue.models:
            return self._catalogue.models[model]
        for info, _ in await self.saved_infos():
            if info.id == model and info.known:
                return info
        if not fetch:
            return None
        try:
            return (await self.catalogue()).models.get(model)
        except UpstreamError:
            return None

    # -- LLMBackend --

    async def list_models(self) -> list[str]:
        """The saved models: what the model screen offers. Nothing is fetched."""
        return [row["id"] for row in await self.saved.saved_models()]

    async def describe_models(self) -> list[dict[str, Any]]:
        """The saved models as ``/api/models`` lists them (see ``docs/plan.md``),
        from the database alone: their ``name`` is the id (as an Ollama model's is
        its name), ``title`` the display name. The fields of an Ollama model that
        mean nothing here are null, so the page can treat both alike."""
        models = []
        for info, offered in await self.saved_infos():
            described = info.describe()
            models.append(
                {
                    **described,
                    "name": info.id,
                    "title": info.name,
                    "size": None,
                    "parameter_size": None,
                    "quantization_level": None,
                    "family": None,
                    "capabilities": ["thinking"] if info.reasoning else [],
                    "loaded": False,
                    "offered": offered,
                    "known": info.known,
                }
            )
        return models

    async def has_model(self, model: str) -> bool | None:
        """Whether OpenRouter offers ``model``: a saved one is taken as it is, any
        other is looked up in the catalogue (fetched if needed). None when the
        catalogue cannot be had."""
        if model in await self.list_models():
            return True
        try:
            return model in (await self.catalogue()).models
        except UpstreamError:
            return None

    async def context_length(self, model: str) -> int | None:
        info = await self.model_info(model, fetch=True)
        return info.context_length if info is not None else None

    def think_option(self, reasoning: str, *, side: bool = False) -> Think:
        return think_option(reasoning, side=side)

    async def reasoning_choices(self, model: str) -> tuple[str, ...]:
        """From what is known of the model (the catalogue read now if need be); all
        of them when nothing is."""
        info = await self.model_info(model, fetch=True)
        if info is None:
            return reasoning_choices(None, known=False)
        return reasoning_choices(info.reasoning, known=info.known)

    async def body(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        stream: bool,
        think: Think,
        fast_provider: bool,
    ) -> dict[str, Any]:
        """A chat request: the messages, the provider preferences and the reasoning
        (for off and the least reasoning, from what is known of the model)."""
        if messages and messages[-1]["role"] == "assistant":
            # A reply to go on with (see ``unheard``): some providers refuse an
            # assistant message that ends in whitespace. The model then writes the
            # space itself, or not (``replies.continued`` puts it in).
            last = {**messages[-1], "content": messages[-1]["content"].rstrip()}
            messages = [*messages[:-1], last]
        body: dict[str, Any] = {"model": model, "messages": messages, "stream": stream}
        provider: dict[str, Any] = {}
        if not self.allow_data_collection:
            provider["data_collection"] = "deny"
        if fast_provider:
            provider["sort"] = "latency"
        if provider:
            body["provider"] = provider
        info = None
        if think is False or think == CHEAPEST:
            info = await self.model_info(model, fetch=True)
        reasoning = reasoning_field(think, info)
        if reasoning is not None:
            body["reasoning"] = reasoning
        return body

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        limit: float,
        *,
        context_size: int,
        keep_alive: int,
        think: Think,
        fast_provider: bool = True,
    ) -> str:
        """A request that is not streamed. An error can come with HTTP 200, as an
        answer with only an ``error``."""
        url = f"{self.url}/chat/completions"
        body = await self.body(
            model, messages, stream=False, think=think, fast_provider=fast_provider
        )
        try:
            async with asyncio.timeout(limit):
                response = await self.client.post(
                    url, json=body, headers=self._auth(), timeout=limit
                )
        except (httpx.HTTPError, TimeoutError) as e:
            raise self._transport_error("POST", url, e) from None
        if response.is_error:
            raise self._status_error("POST", url, response)
        try:
            reply = response.json()
        except ValueError:
            raise UpstreamError(f"POST {url}: the answer is not JSON") from None
        if not isinstance(reply, dict):
            raise UpstreamError(f"POST {url}: unexpected answer")
        if reply.get("error"):
            raise self._reported_error(url, reply["error"])
        try:
            choice = reply["choices"][0]
            content = choice["message"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError) as e:
            raise UpstreamError(f"POST {url}: unexpected answer: {e!r}") from None
        if not isinstance(content, str):
            raise UpstreamError(f"POST {url}: the answer's content is not text")
        end = StreamEnd(
            choice.get("finish_reason"), _text(reply.get("provider")), reply.get("usage")
        )
        counts = usage_of(end, model)
        logger.info(
            f"OpenRouter chat on {model}: {counts.detail if counts else 'no usage reported'}"
        )
        return content

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        context_size: int,
        keep_alive: int,
        think: Think,
        fast_provider: bool = True,
    ) -> AsyncIterator[ChatPiece]:
        """Each chunk's ``delta.content`` as text and ``delta.reasoning`` as reasoning
        (``delta.reasoning_details`` repeats the same text and is not read); the last
        piece has the usage. Two chunks end a reply, both with its ``finish_reason``,
        the second with the ``usage``, so the stream is read up to ``[DONE]``. An
        error before the stream starts comes as an HTTP status, after it as a chunk
        with a top-level ``error``. A stream that ends without ``[DONE]`` and without
        any reason to stop was cut off (``kind`` "cut")."""
        url = f"{self.url}/chat/completions"
        body = await self.body(
            model, messages, stream=True, think=think, fast_provider=fast_provider
        )
        end = StreamEnd()
        try:
            async with self.client.stream(
                "POST", url, json=body, headers=self._auth(), timeout=CHAT_TIMEOUT
            ) as response:
                if response.is_error:
                    await response.aread()
                    raise self._status_error("POST", url, response)
                async for event in sse_events(response.aiter_lines()):
                    if event.strip() == "[DONE]":
                        end.done = True
                        break
                    piece = self._chunk(url, event, end)
                    if piece is not None:
                        yield piece
        except httpx.HTTPError as e:
            raise self._transport_error("POST", url, e) from None
        if not end.done and end.finish is None:
            raise UpstreamError(f"POST {url}: the answer ended before its end", "cut")
        yield ChatPiece(done=True, usage=usage_of(end, model))

    def _chunk(self, url: str, event: str, end: StreamEnd) -> ChatPiece | None:
        """One chunk of a streamed answer as a piece (None if it has no text), noting
        what it says of the end in ``end``."""
        try:
            chunk = json.loads(event)
        except ValueError:
            raise UpstreamError(f"POST {url}: a piece of the answer is not JSON") from None
        if not isinstance(chunk, dict):
            raise UpstreamError(f"POST {url}: unexpected piece of the answer")
        if chunk.get("error"):
            raise self._reported_error(url, chunk["error"])
        end.provider = _text(chunk.get("provider")) or end.provider
        if isinstance(chunk.get("usage"), dict):
            end.usage = chunk["usage"]
        choices = chunk.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        if not isinstance(choice, dict):
            return None
        if choice.get("finish_reason"):
            end.finish = str(choice["finish_reason"])
            if end.finish == "error":
                raise self._reported_error(url, "the provider failed")
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        text = delta.get("content") if isinstance(delta.get("content"), str) else ""
        reasoning = delta.get("reasoning") if isinstance(delta.get("reasoning"), str) else ""
        if not text and not reasoning:
            return None
        return ChatPiece(text=text, reasoning=reasoning)

    # -- the key --

    async def key_status(self, key: Secret | None = None) -> dict[str, Any]:
        """What OpenRouter says of ``key`` (by default the stored one), from one
        request (``GET /key``): ``valid`` false with the reason in ``error`` for a key
        it does not accept, else its spending ``limit`` (null: none), what is left of
        it (``limit_remaining``, the remaining credit), when that resets, what it has
        spent (``usage``), whether it is a free-tier key and when it expires
        (``expires_at``, null: never). Never the key, nor its ``label``, which shows
        part of it. Raises ``UpstreamError`` when OpenRouter cannot be asked."""
        try:
            data = (await self._get("/key", auth=True, key=key)).get("data")
        except UpstreamError as e:
            if e.status == 401:
                return {"valid": False, "error": explain_openrouter(e)}
            raise
        except AttributeError:
            raise UpstreamError("GET /key: unexpected answer", "invalid") from None
        if not isinstance(data, dict):
            raise UpstreamError("GET /key: unexpected answer", "invalid")

        def number(value: Any) -> float | None:
            return (
                float(value)
                if isinstance(value, int | float) and not isinstance(value, bool)
                else None
            )

        free = data.get("is_free_tier")
        return {
            "valid": True,
            "error": None,
            "limit": number(data.get("limit")),
            "limit_remaining": number(data.get("limit_remaining")),
            "limit_reset": _text(data.get("limit_reset")),
            "usage": number(data.get("usage")),
            "is_free_tier": free if isinstance(free, bool) else None,
            "expires_at": _text(data.get("expires_at")),
        }
