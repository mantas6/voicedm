"""Access to the upstream services: the LLM servers, each through a backend (Ollama's
in ``OllamaBackend``), and the Chatterbox TTS server."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from loguru import logger

HEALTH_TIMEOUT = 3.0
LIST_TIMEOUT = 10.0
# Loading a large model into memory can take minutes on a cold Ollama.
OLLAMA_WARMUP_TIMEOUT = 300.0
# Seconds to wait for each piece of a streamed chat reply. The first one can come only
# after the model is loaded, which can take minutes.
OLLAMA_CHAT_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
WARMUP_TEXT = "Hi."
# Seconds to wait for Ollama to unload a model: it only marks it to go and answers.
OLLAMA_UNLOAD_TIMEOUT = 10.0
# Ollama keeps a model asked to stay for no limit until a time centuries away; one
# that ends further away than this is shown as kept with no limit.
NO_LIMIT_AFTER = timedelta(days=3650)
# A quoted name in an error message, such as a model's.
QUOTED = re.compile(r'"[^"]*"')
# Sent with every request to the voice server: it closes the connection once it has
# answered, so voicedm keeps no connection to it open between requests. A voice
# server that is started on demand and stopped after a while without connections (by
# a socket proxy, say) can then stop once no call needs it; an idle connection kept
# for the next request would count as one.
NO_KEEP_ALIVE = {"Connection": "close"}


def ollama_body(
    model: str, context_size: int, keep_alive: int, *, think: Think, **fields: Any
) -> dict[str, Any]:
    """The body of every request to Ollama that uses a model (all but an unload).

    Ollama keeps one copy of a model loaded with one context size, and reloads it,
    losing the cache of what it has read, for a request that asks for another size or
    for none (the server's default); so every request sends the session's
    ``context_size``. ``keep_alive`` (seconds, -1 for no limit) is how long the model
    then stays loaded after the request: each request restarts that timer with its
    own value, and one without it would leave the previous one.

    ``think`` asks the model to reason before it answers (true) or not to (false);
    None sends nothing, and the model does as it does by default. Every caller has to
    say which (see ``think_option``). The option changes only how the model writes,
    so a change never reloads it. Only a yes or no is sent: Ollama's own effort
    levels are not used.
    """
    body = {
        "model": model,
        **fields,
        "keep_alive": keep_alive,
        "options": {"num_ctx": context_size},
    }
    if isinstance(think, bool):
        body["think"] = think
    return body


def think_option(reasoning: str, *, side: bool = False) -> bool | None:
    """Ollama's ``think`` option for a session's ``reasoning`` setting ("default",
    "on" or "off"; see ``config.REASONINGS``): None (not sent) for the model's own
    default. An effort level, which only OpenRouter models offer, sends nothing.

    A ``side`` request, one whose answer is not spoken (a summary), never asks for
    reasoning: there it only costs time. It asks for none when the setting is off.
    """
    if reasoning == "off":
        return False
    if reasoning == "on" and not side:
        return True
    return None


# Status codes that are about the account or the service, never about an option.
NOT_REFUSALS = (401, 402, 403, 404, 408, 429)


def think_refused(error: UpstreamError) -> bool:
    """Whether a server refused a request because of its reasoning option.

    Ollama answers ``think: true`` for a model it does not list as able to reason
    with HTTP 400 and "<model> does not support thinking"; other versions may refuse
    other values in other words, which all name the option. OpenRouter is taken to
    answer a ``reasoning`` a model does not take (such as turning off one that always
    reasons) with a 400 whose message speaks of reasoning or its effort, before the
    stream or as its first chunk. A model's name, which a message quotes, does not
    count: it may have "think" in it.
    """
    if error.kind not in ("status", "error") or error.status is None:
        return False
    if not 400 <= error.status < 500 or error.status in NOT_REFUSALS:
        return False
    detail = QUOTED.sub("", error.detail).lower()
    return any(word in detail for word in ("think", "reasoning", "effort"))


OLLAMA = "the language model server (Ollama)"
OPENROUTER = "OpenRouter"
CHATTERBOX = "the voice server (Chatterbox)"


class UpstreamError(RuntimeError):
    """An upstream request failed or returned something unusable.

    ``kind`` says how: ``unreachable`` (no connection), ``timeout``, ``status`` (an
    HTTP error status, in ``status``, with the server's own message in ``detail``),
    ``error`` (an error reported in the middle of an answer, in ``detail``, with the
    code the server gives it in ``status``, if any), ``cut`` (a streamed answer that
    stopped before its end), ``invalid`` (an answer that could not be used) or
    ``empty`` (nothing installed) or ``nokey`` (OpenRouter without a stored key).
    ``meta`` has what else a server says of it (for OpenRouter, its ``error_type``,
    ``limit_source`` and ``routing_step``).
    """

    def __init__(
        self,
        message: str,
        kind: str = "invalid",
        status: int | None = None,
        detail: str = "",
        meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.detail = detail
        self.meta = meta or {}


def error_detail(response: httpx.Response) -> str:
    """The short reason an upstream gives in an error response, if any."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:200].strip()
    if isinstance(body, dict):
        for key in ("error", "detail", "message"):
            if isinstance(body.get(key), str):
                return body[key][:200]
    return ""


def ollama_service(server: str) -> str:
    """How messages name the Ollama server ``server`` when several are configured."""
    return f"{OLLAMA} at {server}"


def explain(error: UpstreamError, service: str, what: str = "") -> str:
    """A message for the page about a failed request to ``service`` (how a backend
    names its LLM server, such as ``OLLAMA``, an ``ollama_service`` or ``OPENROUTER``,
    or ``CHATTERBOX``). ``what`` names the model or voice the request was for."""
    if service == OPENROUTER:
        from voicedm.openrouter import explain_openrouter

        return explain_openrouter(error, what)
    llm = service != CHATTERBOX
    if error.kind == "unreachable":
        return f"Cannot reach {service}."
    if error.kind == "empty":
        listed = "no models are installed" if llm else "no voices are offered"
        return f"On {service}, {listed}."
    if error.kind == "timeout":
        return f"{service[0].upper()}{service[1:]} did not answer in time."
    if error.kind == "status":
        if error.status == 404 and what:
            kind = "model" if llm else "voice"
            return f"The {kind} “{what}” is not available on {service}. Pick another in Settings."
        detail = f": {error.detail}" if error.detail else ""
        return f"{service[0].upper()}{service[1:]} returned an error (HTTP {error.status}){detail}"
    if error.kind == "error":
        return f"{service[0].upper()}{service[1:]} reported an error: {error.detail}"
    return f"{service[0].upper()}{service[1:]} sent an answer that could not be used."


def http_failure(method: str, url: str, e: httpx.HTTPError) -> UpstreamError:
    """The ``UpstreamError`` for an ``httpx`` error of a request."""
    if isinstance(e, httpx.HTTPStatusError):
        status, detail = e.response.status_code, error_detail(e.response)
        return UpstreamError(f"{method} {url}: HTTP {status}: {detail}", "status", status, detail)
    if isinstance(e, httpx.TransportError):
        kind = "timeout" if isinstance(e, httpx.TimeoutException) else "unreachable"
        return UpstreamError(f"{method} {url}: {e!r}", kind)
    return UpstreamError(f"{method} {url}: {e!r}")


async def request_json(
    client: httpx.AsyncClient, method: str, url: str, limit: float, **kwargs: Any
) -> Any:
    """Send a request and return its JSON body (None for another kind of body),
    raising ``UpstreamError`` on failure. ``limit`` bounds the whole request, in
    seconds."""
    # httpx timeouts apply per phase; asyncio.timeout bounds the whole request.
    try:
        async with asyncio.timeout(limit):
            response = await client.request(method, url, timeout=limit, **kwargs)
            response.raise_for_status()
    except TimeoutError as e:
        raise UpstreamError(f"{method} {url}: timed out after {limit:g}s", "timeout") from e
    except httpx.HTTPError as e:
        raise http_failure(method, url, e) from e
    if response.headers.get("content-type", "").startswith("application/json"):
        try:
            return response.json()
        except ValueError as e:
            raise UpstreamError(f"{method} {url}: invalid JSON: {e}") from e
    return None


async def reachable(client: httpx.AsyncClient, url: str, **kwargs: Any) -> bool:
    """Whether a GET of ``url`` succeeds within ``HEALTH_TIMEOUT``."""
    timeout = HEALTH_TIMEOUT
    try:
        async with asyncio.timeout(timeout):
            response = await client.get(url, timeout=timeout, **kwargs)
    except (httpx.HTTPError, TimeoutError):
        return False
    return response.is_success


# The value sent for a session's reasoning setting: None (nothing sent, the model
# does as it does by default), whether to reason, or (OpenRouter) an effort level or
# the least reasoning a model allows. Each backend makes it from the setting
# (``LLMBackend.think_option``) and turns it into its request.
Think = bool | str | None


@dataclass(frozen=True, slots=True)
class Usage:
    """The token counts of a finished request, as its backend reports them, and the
    backend's own line about it for the log (``detail``); what it cost (``cost``, in
    the server's credits) and how many of the reply tokens were reasoning, when the
    server says."""

    prompt_tokens: int
    reply_tokens: int
    detail: str
    cost: float | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class ChatPiece:
    """One piece of a streamed reply, the same from every backend: answer ``text``,
    ``reasoning`` text (never spoken or kept, only counted), and on the last piece
    ``done`` with the ``usage``, when the backend reports it."""

    text: str = ""
    reasoning: str = ""
    done: bool = False
    usage: Usage | None = None


# What an LLM backend may be able to do besides listing models and chatting. A
# backend lists the ones it has in ``capabilities``; callers ask ``Upstreams.can``
# rather than checking which kind of server it is, and ``Upstreams`` does nothing for
# a backend that lacks one.
# The values of the Reasoning setting an Ollama model offers.
OLLAMA_REASONINGS = ("default", "on", "off")

HEALTH = "health"  # the health check the page polls may ask it
WARM_UP = "warm_up"  # loads a model before the first request needs it
UNLOAD = "unload"  # unloads a model, and lists the ones it has loaded for that
MEMORY = "memory"  # tells which models it has loaded and the memory they hold
LOADED_CONTEXT = "loaded_context"  # tells the context size a model really got


class LLMBackend(ABC):
    """One LLM server, under its ``name``: what ``Upstreams`` passes the calls for
    that server to.

    Every backend lists its models and chats; what else it can do is in
    ``capabilities``. The methods for the others do nothing here, and ``Upstreams``
    does not call them for a backend that lacks them.
    """

    capabilities: frozenset[str] = frozenset()
    # What kind of server it is, for the page ("ollama", "openrouter").
    kind: str = ""

    def __init__(self, name: str, client: httpx.AsyncClient) -> None:
        self.name = name
        self.client = client

    @abstractmethod
    def service(self, alone: bool) -> str:
        """How messages name this server; ``alone`` when it is the only LLM server."""

    @property
    def label(self) -> str:
        """How a short message names it ("not available on …")."""
        return self.name

    @property
    def present(self) -> bool:
        """Whether the server is offered now. An Ollama server always is; OpenRouter
        only while a key is stored."""
        return True

    def think_option(self, reasoning: str, *, side: bool = False) -> Think:
        """The think value for a session's ``reasoning`` setting (Ollama's: see
        ``think_option``); ``side`` for a request whose answer is not spoken."""
        return think_option(reasoning, side=side)

    async def reasoning_choices(self, model: str) -> tuple[str, ...]:
        """The values of the Reasoning setting ``model`` offers (Ollama's: Model
        default, On and Off for every model)."""
        return OLLAMA_REASONINGS

    async def has_model(self, model: str) -> bool | None:
        """Whether it offers ``model``; None when it cannot tell now. Raises
        ``UpstreamError`` when it cannot be asked."""
        return model in await self.list_models()

    async def context_length(self, model: str) -> int | None:
        """The most tokens of context ``model`` takes, if the server says."""
        return None

    async def ok(self) -> bool:
        """Whether the server answers (``HEALTH``)."""
        return True

    @abstractmethod
    async def list_models(self) -> list[str]:
        """The names of the models it offers, in its order."""

    @abstractmethod
    async def describe_models(self) -> list[dict[str, Any]]:
        """The models it offers, with what helps to choose one (for ``/api/models``)."""

    @abstractmethod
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
        """A one-off chat request, not streamed; the reply text without reasoning.
        ``limit`` bounds the whole request, in seconds. ``fast_provider`` asks a
        server that picks among providers for the one that answers first."""

    @abstractmethod
    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        context_size: int,
        keep_alive: int,
        think: Think,
        fast_provider: bool = True,
    ) -> AsyncIterator[ChatPiece]:
        """A streamed chat request, piece by piece. Raises ``UpstreamError`` on
        failure, also for an error reported in the middle of the answer. Leaving the
        iteration early closes the connection, which stops the generation."""

    async def warm_up(self, model: str, *, context_size: int, keep_alive: int) -> None:
        """Load ``model`` before the first request needs it (``WARM_UP``)."""
        return None

    async def unload(self, model: str) -> None:
        """Unload ``model`` now (``UNLOAD``)."""
        return None

    async def loaded_models(self) -> list[str]:
        """The models it has loaded (``UNLOAD``)."""
        return []

    async def loaded_memory(self) -> list[dict[str, Any]]:
        """The models it has loaded and the memory they hold (``MEMORY``)."""
        return []

    async def loaded_context(self, model: str) -> int | None:
        """The context size ``model`` was loaded with (``LOADED_CONTEXT``)."""
        return None


class OllamaBackend(LLMBackend):
    """An Ollama server at ``url``, through its native API."""

    capabilities = frozenset({HEALTH, WARM_UP, UNLOAD, MEMORY, LOADED_CONTEXT})
    kind = "ollama"

    def __init__(self, name: str, url: str, client: httpx.AsyncClient) -> None:
        super().__init__(name, client)
        self.url = url.rstrip("/")

    def service(self, alone: bool) -> str:
        """Plain "Ollama" while it is the only server, so a single-server setup reads
        as it always did."""
        return OLLAMA if alone else ollama_service(self.name)

    async def ok(self) -> bool:
        return await reachable(self.client, f"{self.url}/api/tags")

    async def installed_models(self) -> list[dict[str, Any]]:
        """The models installed (``/api/tags``), in the order Ollama lists them, each
        as ``_installed_model`` gives it."""
        url = f"{self.url}/api/tags"
        body = await request_json(self.client, "GET", url, LIST_TIMEOUT)
        try:
            return [_installed_model(m) for m in body["models"]]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/tags response: {e!r}") from e

    async def list_models(self) -> list[str]:
        return [m["name"] for m in await self.installed_models()]

    async def describe_models(self) -> list[dict[str, Any]]:
        """The installed models (see ``_installed_model``), each with ``loaded``:
        whether the server has it in memory now (``/api/ps``). Both lists are asked
        for at the same time. When the loaded models cannot be had, none is marked;
        the listing still stands."""

        async def loaded() -> set[str]:
            try:
                return {m["name"] for m in await self.loaded_memory()}
            except UpstreamError as e:
                logger.info(f"Not marking the loaded models of {self.name}: {e}")
                return set()

        models, names = await asyncio.gather(self.installed_models(), loaded())
        return [
            {
                **m,
                "loaded": m["name"] in names,
                "reasoning_choices": list(OLLAMA_REASONINGS),
                "reasoning_default": None,
            }
            for m in models
        ]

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
        """Any reasoning comes apart from the text (``message.thinking``) and is
        dropped."""
        url = f"{self.url}/api/chat"
        body = ollama_body(
            model, context_size, keep_alive, think=think, messages=messages, stream=False
        )
        reply = await request_json(self.client, "POST", url, limit, json=body)
        try:
            content = reply["message"]["content"]
        except (TypeError, KeyError) as e:
            raise UpstreamError(f"unexpected /api/chat response: {e!r}") from e
        if not isinstance(content, str):
            raise UpstreamError("unexpected /api/chat response: content is not text")
        logger.info(f"Ollama chat on {model} ({self.name}): {usage(reply)}")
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
        """Each line Ollama sends as a piece: ``message.content`` is the text,
        ``message.thinking`` the reasoning, and the last line has ``done`` and the
        token counts."""
        url = f"{self.url}/api/chat"
        body = ollama_body(
            model, context_size, keep_alive, think=think, messages=messages, stream=True
        )
        try:
            async with self.client.stream(
                "POST", url, json=body, timeout=OLLAMA_CHAT_TIMEOUT
            ) as response:
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.strip():
                        yield _ollama_piece(_chat_piece(url, line))
        except httpx.HTTPError as e:
            raise http_failure("POST", url, e) from e

    async def warm_up(self, model: str, *, context_size: int, keep_alive: int) -> None:
        """A generate request without a prompt only loads the model, and leaves the
        cache of a model already loaded with that size alone.

        It sends no ``think``: nothing is written, so it would change nothing, and
        asking a model Ollama does not list as able to reason to would get the
        warm-up refused."""
        url = f"{self.url}/api/generate"
        body = ollama_body(model, context_size, keep_alive, think=None, stream=False)
        started = time.monotonic()
        await request_json(self.client, "POST", url, OLLAMA_WARMUP_TIMEOUT, json=body)
        # Ollama reports no load time for a request without a prompt.
        logger.info(
            f"Ollama warm-up of {model} ({self.name}), context "
            f"{context_size}: ready in {time.monotonic() - started:.1f}s"
        )

    async def loaded_context(self, model: str) -> int | None:
        """From Ollama's list of loaded models (``/api/ps``); None if it is not loaded
        or cannot be asked. It can be smaller than asked for: Ollama gives a model no
        more than it was made for."""
        url = f"{self.url}/api/ps"
        try:
            body = await request_json(self.client, "GET", url, LIST_TIMEOUT)
            for entry in body["models"]:
                if model in (entry.get("name"), entry.get("model")):
                    size = entry.get("context_length")
                    return size if isinstance(size, int) and size > 0 else None
        except (UpstreamError, TypeError, KeyError) as e:
            logger.info(f"Cannot tell the context size {model} was loaded with: {e!r}")
        return None

    async def loaded_models(self) -> list[str]:
        """The models loaded (``/api/ps``)."""
        url = f"{self.url}/api/ps"
        body = await request_json(self.client, "GET", url, LIST_TIMEOUT)
        try:
            return [entry.get("name") or entry["model"] for entry in body["models"]]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/ps response: {e!r}") from e

    async def loaded_memory(self) -> list[dict[str, Any]]:
        """What is loaded (``/api/ps``): each model's name, the memory it holds
        (``size``, bytes) and how much of it is graphics memory (``vram``), its
        context size and the seconds until it is unloaded (``expires_in``: -1 for no
        limit). A value Ollama does not report is None."""
        url = f"{self.url}/api/ps"
        body = await request_json(self.client, "GET", url, HEALTH_TIMEOUT)
        now = datetime.now(UTC)
        try:
            return [_loaded_model(entry, now) for entry in body["models"]]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/ps response: {e!r}") from e

    async def unload(self, model: str) -> None:
        """A generate request without a prompt and with no time to keep the model
        does only that; it loads nothing that is not loaded."""
        url = f"{self.url}/api/generate"
        body = {"model": model, "keep_alive": 0, "stream": False}
        await request_json(self.client, "POST", url, OLLAMA_UNLOAD_TIMEOUT, json=body)
        logger.info(f"Ollama unloaded {model} ({self.name})")


class Upstreams:
    """Thin client for the LLM servers and Chatterbox over one shared
    ``httpx.AsyncClient``.

    ``ollama`` maps each Ollama server's name (see ``config.server_name``) to its base
    URL, in the configured order; ``backends`` are any other LLM servers, after them.
    Each server has its backend in ``self.backends``, by name, while it is offered
    (``LLMBackend.present``: OpenRouter comes and goes with its key); ``known`` has
    all of them. Methods for one LLM server take its name and pass the call to its
    backend; None means the first one.
    """

    def __init__(
        self,
        ollama: dict[str, str],
        chatterbox_url: str,
        client: httpx.AsyncClient,
        tts_timeout: float = 120.0,
        *,
        backends: Iterable[LLMBackend] = (),
    ) -> None:
        self.known: dict[str, LLMBackend] = {
            name: OllamaBackend(name, url, client) for name, url in ollama.items()
        }
        for backend in backends:
            if backend.name in self.known:
                raise ValueError(f"two LLM servers are called {backend.name!r}")
            self.known[backend.name] = backend
        if not self.known:
            raise ValueError("at least one LLM server is needed")
        self.chatterbox_url = chatterbox_url.rstrip("/")
        self.client = client
        self.tts_timeout = tts_timeout

    @property
    def backends(self) -> dict[str, LLMBackend]:
        """The LLM servers offered now, by name in order."""
        return {name: b for name, b in self.known.items() if b.present}

    @property
    def first_server(self) -> str:
        """The first server offered, or the first known one when none is (OpenRouter
        alone without a key, whose requests then say a key is needed)."""
        return next(iter(self.backends or self.known))

    def backend(self, server: str | None = None) -> LLMBackend:
        """The backend of LLM server ``server`` (None: the first one), offered now
        or not. A name that is not configured is a ``KeyError``: callers resolve a
        stored server first (see ``resolve_server``)."""
        return self.known[server or self.first_server]

    def can(self, server: str | None, capability: str) -> bool:
        """Whether LLM server ``server`` has ``capability`` (such as ``WARM_UP``)."""
        return capability in self.backend(server).capabilities

    def _with(self, capability: str) -> list[str]:
        """The names of the LLM servers that have ``capability``, in order."""
        return [name for name, b in self.backends.items() if capability in b.capabilities]

    def service(self, server: str | None = None) -> str:
        """How messages name an LLM server."""
        return self.backend(server).service(alone=len(self.backends) == 1)

    async def reasoning_choices(self, model: str, server: str | None) -> tuple[str, ...]:
        """The values of the Reasoning setting ``model`` on ``server`` offers."""
        return await self.backend(server).reasoning_choices(model)

    def think_option(self, reasoning: str, server: str | None, *, side: bool = False) -> Think:
        """The think value LLM server ``server`` gets for a session's ``reasoning``
        setting (see ``LLMBackend.think_option``)."""
        return self.backend(server).think_option(reasoning, side=side)

    async def chatterbox_ok(self) -> bool:
        url = f"{self.chatterbox_url}/v1/audio/voices"
        return await reachable(self.client, url, headers=NO_KEEP_ALIVE)

    async def ollama_health(self) -> dict[str, bool]:
        """Whether each LLM server the health check may ask (``HEALTH``: the Ollama
        servers) answers, by name."""
        names = self._with(HEALTH)
        answers = await asyncio.gather(*(self.backends[name].ok() for name in names))
        return dict(zip(names, answers, strict=True))

    def llm_health(self, asked: dict[str, bool]) -> dict[str, bool]:
        """Every LLM server, by name in order: the answer of each one the health
        check asked (``asked``), and true for each it may not ask (OpenRouter), which
        counts as there while it is configured."""
        return {name: asked.get(name, True) for name in self.backends}

    async def health(
        self, chatterbox: bool = False
    ) -> tuple[dict[str, bool | None], dict[str, bool]]:
        """Which upstreams answer, and which Ollama servers, by name. ``ollama`` is
        true while at least one Ollama server answers: a session can then be moved to
        a model there, while a call on a server that is down still fails.

        Chatterbox is asked only with ``chatterbox``, else reported as None: the page
        checks the health every half minute while it is open, and a voice server that
        is stopped after a while without requests must not be kept running (or
        started) by that.
        """
        if not chatterbox:
            servers = await self.ollama_health()
            return {"ollama": any(servers.values()), "chatterbox": None}, servers
        servers, voice = await asyncio.gather(self.ollama_health(), self.chatterbox_ok())
        return {"ollama": any(servers.values()), "chatterbox": voice}, servers

    async def list_models(self, server: str | None = None) -> list[str]:
        """The names of the models one LLM server offers, in the order it lists them."""
        return await self.backend(server).list_models()

    async def describe_models(self, server: str | None = None) -> list[dict[str, Any]]:
        """The models one LLM server offers with what helps to choose one; for an
        Ollama server see ``OllamaBackend.describe_models``."""
        return await self.backend(server).describe_models()

    async def list_all_models(
        self, *, details: bool = False
    ) -> dict[str, list[str] | list[dict[str, Any]] | UpstreamError]:
        """Each LLM server's models, by name in the configured order, or why they
        could not be listed. The servers are asked at the same time, and one that is
        down does not hide the others. Each model is its name, or with ``details`` as
        ``describe_models`` gives it."""
        ask = self.describe_models if details else self.list_models

        async def one(name: str) -> list[str] | list[dict[str, Any]] | UpstreamError:
            try:
                return await ask(name)
            except UpstreamError as e:
                logger.warning(f"Listing the models of {name} failed: {e}")
                return e

        listings = await asyncio.gather(*(one(name) for name in self.backends))
        return dict(zip(self.backends, listings, strict=True))

    async def resolve_server(self, model: str, stored: str | None) -> str:
        """The server a session's ``model`` runs on: the ``stored`` one while it is
        configured, else the first server that lists the model, else the first server
        (whose "model not available" error then says what is wrong).

        Sessions from before several servers could be configured have none stored,
        and a stored server can have been removed from the configuration since.
        """
        if stored in self.known:
            return stored  # OpenRouter without a key too: its error says so
        if len(self.backends) > 1:
            for name, models in (await self.list_all_models()).items():
                if isinstance(models, list) and model in models:
                    return name
        return self.first_server

    async def list_voices(self) -> list[str]:
        """Voices offered by the Chatterbox server."""
        url = f"{self.chatterbox_url}/v1/audio/voices"
        body = await request_json(self.client, "GET", url, LIST_TIMEOUT, headers=NO_KEEP_ALIVE)
        try:
            voices = body["voices"]
            return [v if isinstance(v, str) else v["name"] for v in voices]
        except (TypeError, KeyError) as e:
            raise UpstreamError(f"unexpected /v1/audio/voices response: {e!r}") from e

    async def resolve_model(self, preferred: str | None) -> tuple[str, str | None]:
        """The model and server of a first session.

        A configured ``preferred`` model is always taken, on the first server that
        lists it. If none does (or none answers), it gets no server, which is then
        found when the model is used. With a single server nothing needs asking.
        Without ``preferred``: the first model of the first server that answers.
        A server whose health is not asked (OpenRouter, whose models are the saved
        ones) is a fallback only: its first model is taken when no other server is
        configured or every other one answered with none, never because another one
        is down, which would send the first conversation to a paid service unasked.
        """
        if not self.backends:
            raise UpstreamError("no LLM server is offered", "nokey")
        if preferred and len(self.backends) == 1:
            return preferred, self.first_server
        listings = await self.list_all_models()
        answered = {name: m for name, m in listings.items() if isinstance(m, list)}
        if preferred:
            found = (name for name, models in answered.items() if preferred in models)
            return preferred, next(found, None)
        fallback = set(self.backends) - set(self._with(HEALTH))
        down = len(answered) < len(listings)
        for name, models in answered.items():
            if models and not (name in fallback and down):
                return models[0], name
        failed = [e for e in listings.values() if isinstance(e, UpstreamError)]
        if failed:
            raise failed[0]  # why the first server that did not answer did not
        raise UpstreamError("no models are installed or saved", "empty")

    async def resolve_voice(self, preferred: str | None) -> str:
        """``preferred`` if set, else the first listed voice."""
        if preferred:
            return preferred
        voices = await self.list_voices()
        if not voices:
            raise UpstreamError("Chatterbox lists no voices", "empty")
        return voices[0]

    async def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        limit: float,
        server: str | None = None,
        *,
        context_size: int,
        keep_alive: int,
        think: Think,
        fast_provider: bool = True,
    ) -> str:
        """A one-off chat request to LLM server ``server``, not streamed; the reply
        text, without any reasoning.

        Used for side requests such as summarisation, apart from the call's own LLM.
        ``limit`` bounds the whole request, in seconds.
        """
        return await self.backend(server).chat(
            model,
            messages,
            limit,
            context_size=context_size,
            keep_alive=keep_alive,
            think=think,
            fast_provider=fast_provider,
        )

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        server: str | None,
        *,
        context_size: int,
        keep_alive: int,
        think: Think,
        fast_provider: bool = True,
    ) -> AsyncIterator[ChatPiece]:
        """A streamed chat request to LLM server ``server``: the answer piece by piece
        (see ``ChatPiece``). Raises ``UpstreamError`` on failure, also for an error
        the server reports in the middle of the answer.

        Leaving the iteration early (an interruption) closes the connection, which
        makes the server stop generating.
        """
        return self.backend(server).stream_chat(
            model,
            messages,
            context_size=context_size,
            keep_alive=keep_alive,
            think=think,
            fast_provider=fast_provider,
        )

    async def warm_up_chatterbox(self, voice: str) -> None:
        """Synthesize one word so a stopped TTS server starts and loads its model."""
        url = f"{self.chatterbox_url}/v1/audio/speech"
        body = {"model": "chatterbox", "input": WARMUP_TEXT, "voice": voice}
        await request_json(
            self.client, "POST", url, self.tts_timeout, json=body, headers=NO_KEEP_ALIVE
        )

    async def warm_up_model(
        self, model: str, server: str | None, *, context_size: int, keep_alive: int
    ) -> str | None:
        """Load ``model`` on LLM server ``server`` with ``context_size`` for
        ``keep_alive``. None if it answered (or there is nothing to load: a server
        without ``WARM_UP``), else a message saying why not."""
        if not self.backend(server).present:
            # Nothing to load, but the call cannot go on there: the page says why.
            error = UpstreamError(f"{server} is not offered", "nokey")
            return explain(error, self.service(server), model)
        if not self.can(server, WARM_UP):
            return None
        try:
            await self.backend(server).warm_up(
                model, context_size=context_size, keep_alive=keep_alive
            )
        except UpstreamError as e:
            logger.warning(f"Warm-up of {model} on {server or self.first_server} failed: {e}")
            return explain(e, self.service(server), model)
        return None

    async def warm_up_voice(self, voice: str) -> str | None:
        """Start Chatterbox with ``voice``. None if it answered, else why not."""
        try:
            await self.warm_up_chatterbox(voice)
        except UpstreamError as e:
            logger.warning(f"Warm-up of Chatterbox failed: {e}")
            return explain(e, CHATTERBOX, voice)
        return None

    async def loaded_context(self, model: str, server: str | None) -> int | None:
        """The context size LLM server ``server`` loaded ``model`` with; None if it
        is not loaded, cannot be asked or does not tell (no ``LOADED_CONTEXT``)."""
        if not self.can(server, LOADED_CONTEXT):
            return None
        return await self.backend(server).loaded_context(model)

    async def context_limit(self, model: str, server: str | None) -> int | None:
        """The most context ``model`` gets on ``server``: the size it was loaded with
        where the server tells (Ollama), else the most the model takes, where the
        server says (OpenRouter's ``context_length``); None if neither is known."""
        if self.can(server, LOADED_CONTEXT):
            return await self.backend(server).loaded_context(model)
        try:
            return await self.backend(server).context_length(model)
        except UpstreamError as e:
            logger.info(f"Cannot tell how much context {model} takes: {e}")
            return None

    async def memory_all(self) -> dict[str, list[dict[str, Any]] | UpstreamError]:
        """The loaded models of each LLM server that tells them (``MEMORY``; see
        ``OllamaBackend.loaded_memory``), by name in the configured order, or why
        they could not be had. The servers are asked at the same time, with a short
        timeout, and one that is down hides none of the others."""

        async def one(name: str) -> list[dict[str, Any]] | UpstreamError:
            try:
                return await self.backends[name].loaded_memory()
            except UpstreamError as e:
                logger.info(f"Listing the loaded models of {name} failed: {e}")
                return e

        names = self._with(MEMORY)
        answers = await asyncio.gather(*(one(name) for name in names))
        return dict(zip(names, answers, strict=True))

    async def release(self, model: str, server: str | None) -> bool:
        """Unload ``model`` from ``server`` when a session leaves it; whether that
        worked (a server without ``UNLOAD`` has nothing to unload). A failure is only
        logged: it must not stop the switch."""
        if not self.can(server, UNLOAD):
            return True
        try:
            await self.backend(server).unload(model)
        except UpstreamError as e:
            logger.warning(f"Unloading {model} from {server or self.first_server} failed: {e}")
            return False
        return True

    async def unload_all(self) -> dict[str, tuple[list[str], UpstreamError | None]]:
        """Unload every model each LLM server that can (``UNLOAD``) has loaded,
        whoever loaded it. By server name, in the configured order: the models
        unloaded, and why not all of them could be (or the list could not be had), if
        so. The servers are asked at the same time."""

        async def one(name: str) -> tuple[list[str], UpstreamError | None]:
            backend = self.backends[name]
            try:
                loaded = await backend.loaded_models()
            except UpstreamError as e:
                logger.warning(f"Listing the loaded models of {name} failed: {e}")
                return [], e
            unloaded: list[str] = []
            failed: UpstreamError | None = None
            for model in loaded:
                try:
                    await backend.unload(model)
                    unloaded.append(model)
                except UpstreamError as e:
                    logger.warning(f"Unloading {model} from {name} failed: {e}")
                    failed = failed or e
            return unloaded, failed

        names = self._with(UNLOAD)
        results = await asyncio.gather(*(one(name) for name in names))
        return dict(zip(names, results, strict=True))

    async def check_model(self, model: str, server: str | None) -> str | None:
        """Whether ``model`` is offered on LLM server ``server`` or, without one, on
        any of them. A message saying it is not, or None.

        A server that cannot be asked right now does not block the change: it is only
        checked when it answers.
        """
        if server and not self.backend(server).present:
            return explain(UpstreamError(f"{server} is not offered", "nokey"), OPENROUTER, model)
        names = [server] if server else list(self.backends)
        answered = True
        for name in names:
            try:
                found = await self.backend(name).has_model(model)
            except UpstreamError as e:
                logger.info(f"Not checking the model {model!r} on {name}: not available: {e}")
                found = None
            if found:
                return None
            if found is None:
                answered = False
        if not answered:
            return None
        if server:
            where = self.backend(server).label
        elif len(self.backends) > 1:
            where = (
                "any server" if self._with(HEALTH) != list(self.backends) else "any Ollama server"
            )
        else:
            where = self.backend().label if not self._with(HEALTH) else "Ollama"
        return f"The model “{model}” is not available on {where}."

    async def check_voice(self, voice: str) -> str | None:
        """Whether Chatterbox offers ``voice``, like ``check_model``."""
        try:
            available = await self.list_voices()
        except UpstreamError as e:
            logger.info(f"Not checking the voice {voice!r}: Chatterbox not available: {e}")
            return None
        if voice not in available:
            return f"The voice “{voice}” is not available on Chatterbox."
        return None


def usage(reply: dict) -> str:
    """The token counts and times of a finished Ollama request, for the log."""

    def seconds(key: str) -> float:
        return (reply.get(key) or 0) / 1e9  # Ollama reports nanoseconds

    return (
        f"{reply.get('prompt_eval_count')} prompt tokens in "
        f"{seconds('prompt_eval_duration'):.1f}s, {reply.get('eval_count')} reply tokens "
        f"in {seconds('eval_duration'):.1f}s, loaded in {seconds('load_duration'):.1f}s, "
        f"{seconds('total_duration'):.1f}s in total"
    )


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _installed_model(entry: dict) -> dict[str, Any]:
    """One model of an ``/api/tags`` answer: its ``name``, its ``size`` on disk
    (bytes), its ``parameter_size`` (such as "12B"), ``quantization_level`` (such as
    "Q4_K_M") and ``family``, each None when Ollama does not say, and its
    ``capabilities`` (such as "completion", "thinking"), empty from an Ollama too old
    to report them."""
    details = entry.get("details")
    if not isinstance(details, dict):
        details = {}
    capabilities = entry.get("capabilities")
    if not isinstance(capabilities, list):
        capabilities = []
    return {
        "name": entry["name"],
        "size": _count(entry.get("size")),
        "parameter_size": _text(details.get("parameter_size")),
        "quantization_level": _text(details.get("quantization_level")),
        "family": _text(details.get("family")),
        "capabilities": [c for c in capabilities if isinstance(c, str)],
    }


def _loaded_model(entry: dict, now: datetime) -> dict[str, Any]:
    """One model of an ``/api/ps`` answer, as ``Upstreams.loaded_memory`` gives it."""
    expires_in = None
    try:
        expires = datetime.fromisoformat(entry["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=UTC)
        left = expires - now
        expires_in = -1 if left > NO_LIMIT_AFTER else max(0, int(left.total_seconds()))
    except (KeyError, TypeError, ValueError):
        pass
    return {
        "name": entry.get("name") or entry["model"],
        "size": _count(entry.get("size")),
        "vram": _count(entry.get("size_vram")),
        "context": _count(entry.get("context_length")),
        "expires_in": expires_in,
    }


def _ollama_piece(piece: dict) -> ChatPiece:
    """A line of a streamed ``/api/chat`` answer as a ``ChatPiece``; the last one
    carries the token counts and times."""
    message = piece.get("message") or {}
    done = bool(piece.get("done"))
    counts = None
    if done:
        prompt, reply = piece.get("prompt_eval_count") or 0, piece.get("eval_count") or 0
        counts = Usage(prompt, reply, usage(piece))
    return ChatPiece(
        text=message.get("content") or "",
        reasoning=message.get("thinking") or "",
        done=done,
        usage=counts,
    )


def _chat_piece(url: str, line: str) -> dict:
    """One line of a streamed ``/api/chat`` answer, or the error it reports."""
    try:
        piece = json.loads(line)
    except ValueError as e:
        raise UpstreamError(f"POST {url}: invalid JSON: {e}") from e
    if not isinstance(piece, dict):
        raise UpstreamError(f"POST {url}: unexpected answer: {line[:200]}")
    if isinstance(piece.get("error"), str):
        detail = piece["error"][:200]
        raise UpstreamError(f"POST {url}: {detail}", "error", detail=detail)
    return piece
