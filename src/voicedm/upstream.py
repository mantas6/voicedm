"""Access to the upstream services: the Ollama servers and the Chatterbox TTS servers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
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
    model: str, context_size: int, keep_alive: int, *, think: bool | None, **fields: Any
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
    so a change never reloads it.

    ``context_size`` is a number of tokens: a session's Max is resolved to one first
    (see ``context``), and anything else is a mistake that would reach Ollama.
    """
    if isinstance(context_size, bool) or not isinstance(context_size, int) or context_size <= 0:
        raise ValueError(f"not a context size in tokens: {context_size!r}")
    body = {
        "model": model,
        **fields,
        "keep_alive": keep_alive,
        "options": {"num_ctx": context_size},
    }
    if think is not None:
        body["think"] = think
    return body


def think_option(reasoning: str, *, side: bool = False) -> bool | None:
    """Ollama's ``think`` option for a session's ``reasoning`` setting ("default",
    "on" or "off"; see ``config.REASONINGS``): None (not sent) for the model's own
    default.

    A ``side`` request, one whose answer is not spoken (a summary), never asks for
    reasoning: there it only costs time. It asks for none when the setting is off.
    """
    if reasoning == "off":
        return False
    if reasoning == "on" and not side:
        return True
    return None


def think_refused(error: UpstreamError) -> bool:
    """Whether Ollama refused a request because of its ``think`` option.

    Ollama answers ``think: true`` for a model it does not list as able to reason
    with HTTP 400 and "<model> does not support thinking"; other versions may refuse
    other values in other words, which all name the option. A model's name, which the message
    quotes, does not count: it may have "think" in it.
    """
    if error.kind != "status" or error.status is None or not 400 <= error.status < 500:
        return False
    return error.status != 404 and "think" in QUOTED.sub("", error.detail).lower()


def tools_refused(error: UpstreamError) -> bool:
    """Whether Ollama refused a request because it sent tools: HTTP 400 with "<model>
    does not support tools" for a model whose template takes none."""
    if error.kind != "status" or error.status != 400:
        return False
    return "tools" in QUOTED.sub("", error.detail).lower()


OLLAMA = "the language model server (Ollama)"
CHATTERBOX = "the voice server (Chatterbox)"
# Words in Ollama's reason for a failure that say memory ran out: on loading a model
# ("model requires more system memory ... than is available", "unable to allocate
# CUDA0 buffer", "cudaMalloc failed: out of memory") and while it runs.
OUT_OF_MEMORY = re.compile(r"memory|alloc|\boom\b", re.IGNORECASE)
# What the page adds to such a failure: the context is what a session can change.
TOO_LARGE = (
    "The context size may be too large for the server's memory: choose a smaller one in "
    "Settings, under Model (Context size)."
)


class UpstreamError(RuntimeError):
    """An upstream request failed or returned something unusable.

    ``kind`` says how: ``unreachable`` (no connection), ``timeout``, ``status`` (an
    HTTP error status, in ``status``, with the server's own message in ``detail``),
    ``error`` (an error reported in the middle of a streamed answer, in ``detail``),
    ``invalid`` (an answer that could not be used) or ``empty`` (nothing installed).
    """

    def __init__(
        self, message: str, kind: str = "invalid", status: int | None = None, detail: str = ""
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.detail = detail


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


def chatterbox_service(server: str) -> str:
    """How messages name the Chatterbox server ``server`` when several are configured."""
    return f"{CHATTERBOX} at {server}"


def explain(error: UpstreamError, service: str, what: str = "") -> str:
    """A message for the page about a failed request to ``service`` (``OLLAMA``, an
    ``ollama_service``, ``CHATTERBOX`` or a ``chatterbox_service``). ``what`` names
    the model or voice the request was for."""
    ollama = service.startswith(OLLAMA)
    message = _explained(error, service, what, ollama)
    if ollama and error.kind in ("status", "error") and OUT_OF_MEMORY.search(error.detail):
        message = f"{message.rstrip('.')}. {TOO_LARGE}"
    return message


def _explained(error: UpstreamError, service: str, what: str, ollama: bool) -> str:
    if error.kind == "unreachable":
        return f"Cannot reach {service}."
    if error.kind == "empty":
        listed = "no models are installed" if ollama else "no voices are offered"
        return f"On {service}, {listed}."
    if error.kind == "timeout":
        return f"{service[0].upper()}{service[1:]} did not answer in time."
    if error.kind == "status":
        if error.status == 404 and what:
            kind = "model" if ollama else "voice"
            return f"The {kind} “{what}” is not available on {service}. Pick another in Settings."
        detail = f": {error.detail}" if error.detail else ""
        return f"{service[0].upper()}{service[1:]} returned an error (HTTP {error.status}){detail}"
    if error.kind == "error":
        return f"{service[0].upper()}{service[1:]} reported an error: {error.detail}"
    return f"{service[0].upper()}{service[1:]} sent an answer that could not be used."


class Upstreams:
    """Thin client for the Ollama and Chatterbox servers over one shared
    ``httpx.AsyncClient``.

    ``ollama`` and ``chatterbox`` map each server's name (see ``config.server_name``)
    to its base URL, in the configured order. Methods for one server take its name;
    None means the first one.
    """

    def __init__(
        self,
        ollama: dict[str, str],
        chatterbox: dict[str, str],
        client: httpx.AsyncClient,
        tts_timeout: float = 120.0,
        tool_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not ollama:
            raise ValueError("at least one Ollama server is needed")
        if not chatterbox:
            raise ValueError("at least one Chatterbox server is needed")
        self.ollama = {name: url.rstrip("/") for name, url in ollama.items()}
        self.chatterbox = {name: url.rstrip("/") for name, url in chatterbox.items()}
        self.client = client
        self.tts_timeout = tts_timeout
        # What the tools' requests go through: the network (None), or a fake one in
        # tests. Each request has a client of its own (see ``tools.call_tool``).
        self.tool_transport = tool_transport
        # What ``/api/show`` said a model can do, by server, name and digest (``shown``).
        self._shown: dict[tuple[str, str, str | None], list[str]] = {}

    @property
    def first_server(self) -> str:
        return next(iter(self.ollama))

    def ollama_url(self, server: str | None = None) -> str:
        return self.ollama[server or self.first_server]

    def service(self, server: str | None = None) -> str:
        """How messages name an Ollama server: as plain "Ollama" while there is only
        one, so a single-server setup reads as it always did."""
        if len(self.ollama) == 1:
            return OLLAMA
        return ollama_service(server or self.first_server)

    @property
    def first_voice_server(self) -> str:
        return next(iter(self.chatterbox))

    def voice_server(self, stored: str | None) -> str:
        """The Chatterbox server a session speaks with: the ``stored`` one while it is
        configured, else the first one (the default). Sessions from before several
        could be configured have none stored, and a stored one can have been removed
        from the configuration since."""
        return stored if stored in self.chatterbox else self.first_voice_server

    def chatterbox_url(self, server: str | None = None) -> str:
        return self.chatterbox[server or self.first_voice_server]

    def voice_service(self, server: str | None = None) -> str:
        """How messages name a Chatterbox server: as plain "Chatterbox" while there is
        only one, like ``service``."""
        if len(self.chatterbox) == 1:
            return CHATTERBOX
        return chatterbox_service(server or self.first_voice_server)

    @staticmethod
    def _failed(method: str, url: str, e: httpx.HTTPError) -> UpstreamError:
        """The ``UpstreamError`` for an ``httpx`` error of a request."""
        if isinstance(e, httpx.HTTPStatusError):
            status, detail = e.response.status_code, error_detail(e.response)
            return UpstreamError(
                f"{method} {url}: HTTP {status}: {detail}", "status", status, detail
            )
        if isinstance(e, httpx.TransportError):
            kind = "timeout" if isinstance(e, httpx.TimeoutException) else "unreachable"
            return UpstreamError(f"{method} {url}: {e!r}", kind)
        return UpstreamError(f"{method} {url}: {e!r}")

    async def _request(self, method: str, url: str, limit: float, **kwargs: Any) -> Any:
        """Send a request and return its JSON body, raising ``UpstreamError`` on failure."""
        # httpx timeouts apply per phase; asyncio.timeout bounds the whole request.
        try:
            async with asyncio.timeout(limit):
                response = await self.client.request(method, url, timeout=limit, **kwargs)
                response.raise_for_status()
        except TimeoutError as e:
            raise UpstreamError(f"{method} {url}: timed out after {limit:g}s", "timeout") from e
        except httpx.HTTPError as e:
            raise self._failed(method, url, e) from e
        if response.headers.get("content-type", "").startswith("application/json"):
            try:
                return response.json()
            except ValueError as e:
                raise UpstreamError(f"{method} {url}: invalid JSON: {e}") from e
        return None

    async def _reachable(self, url: str, **kwargs: Any) -> bool:
        timeout = HEALTH_TIMEOUT
        try:
            async with asyncio.timeout(timeout):
                response = await self.client.get(url, timeout=timeout, **kwargs)
        except (httpx.HTTPError, TimeoutError):
            return False
        return response.is_success

    async def ollama_ok(self, server: str | None = None) -> bool:
        return await self._reachable(f"{self.ollama_url(server)}/api/tags")

    async def chatterbox_ok(self, server: str | None = None) -> bool:
        url = f"{self.chatterbox_url(server)}/v1/audio/voices"
        return await self._reachable(url, headers=NO_KEEP_ALIVE)

    async def ollama_health(self) -> dict[str, bool]:
        """Whether each Ollama server answers, by name."""
        answers = await asyncio.gather(*(self.ollama_ok(name) for name in self.ollama))
        return dict(zip(self.ollama, answers, strict=True))

    async def chatterbox_health(self) -> dict[str, bool]:
        """Whether each Chatterbox server answers, by name."""
        answers = await asyncio.gather(*(self.chatterbox_ok(name) for name in self.chatterbox))
        return dict(zip(self.chatterbox, answers, strict=True))

    async def health(
        self, chatterbox: bool = False
    ) -> tuple[dict[str, bool | None], dict[str, bool], dict[str, bool | None]]:
        """Which upstreams answer, which Ollama servers and which Chatterbox servers,
        by name. ``ollama`` is true while at least one Ollama server answers: a
        session can then be moved to a model there, while a call on a server that is
        down still fails; ``chatterbox`` likewise.

        The Chatterbox servers are asked only with ``chatterbox``, else each is
        reported as None: the page checks the health every half minute while it is
        open, and a voice server that is stopped after a while without requests must
        not be kept running (or started) by that.
        """
        if not chatterbox:
            servers = await self.ollama_health()
            voices = dict.fromkeys(self.chatterbox)
            return {"ollama": any(servers.values()), "chatterbox": None}, servers, voices
        servers, voices = await asyncio.gather(self.ollama_health(), self.chatterbox_health())
        upstreams = {"ollama": any(servers.values()), "chatterbox": any(voices.values())}
        return upstreams, servers, voices

    async def installed_models(
        self, server: str | None = None, *, capabilities: bool = False
    ) -> list[dict[str, Any]]:
        """The models installed on one Ollama server (``/api/tags``), in the order it
        lists them, each as ``_installed_model`` gives it. With ``capabilities``, those
        of a model that ``/api/tags`` does not give (an Ollama from before they were
        listed there) are asked of ``/api/show``."""
        url = f"{self.ollama_url(server)}/api/tags"
        body = await self._request("GET", url, LIST_TIMEOUT)
        try:
            models = [_installed_model(m) for m in body["models"]]
            missing = [
                (model, entry.get("digest"))
                for model, entry in zip(models, body["models"], strict=True)
                if not isinstance(entry.get("capabilities"), list)
            ]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/tags response: {e!r}") from e
        if capabilities and missing:
            where = server or self.first_server
            shown = await asyncio.gather(*(self.shown(m["name"], where, d) for m, d in missing))
            for (model, _), found in zip(missing, shown, strict=True):
                model["capabilities"] = found
        return models

    async def shown(self, model: str, server: str, digest: str | None = None) -> list[str]:
        """What ``/api/show`` says ``model`` on ``server`` can do (such as "vision"),
        kept for its digest; empty when it cannot be asked."""
        key = (server, model, digest)
        if key in self._shown:
            return self._shown[key]
        url = f"{self.ollama_url(server)}/api/show"
        try:
            body = await self._request("POST", url, LIST_TIMEOUT, json={"model": model})
            found = body.get("capabilities")
        except (UpstreamError, AttributeError) as e:
            logger.info(f"Cannot tell what {model} on {server} can do: {e}")
            return []
        found = [c for c in found if isinstance(c, str)] if isinstance(found, list) else []
        if digest:
            self._shown[key] = found
        return found

    async def context_limit(self, model: str, server: str | None) -> int | None:
        """The largest context ``model`` on ``server`` was made for, in tokens, as
        ``/api/show`` reports it: in ``model_info``, under its architecture's
        ``<architecture>.context_length`` (the only key ending in ``.context_length``
        for the models seen; failing that, the largest such key); None when it reports
        none. Ollama loads a model with no more than that, whatever is asked: neither a
        model's own ``num_ctx`` parameter nor the server's default context length
        (``OLLAMA_CONTEXT_LENGTH``) holds back a request that sends ``num_ctx``.
        Raises ``UpstreamError`` when it cannot be asked (also for a model the server
        does not have).

        Not kept: the answer follows the model as it is now on the server, so another
        model, server or a model made anew gives its own number.
        """
        url = f"{self.ollama_url(server)}/api/show"
        body = await self._request("POST", url, LIST_TIMEOUT, json={"model": model})
        info = body.get("model_info") if isinstance(body, dict) else None
        if not isinstance(info, dict):
            return None
        found = {
            key: value
            for key, value in info.items()
            if key.endswith(".context_length") and _count(value) and value > 0
        }
        own = f"{info.get('general.architecture')}.context_length"
        return found.get(own) or max(found.values(), default=None)

    async def sees(self, model: str, server: str) -> bool | None:
        """Whether ``model`` on ``server`` can see pictures (its capabilities have
        ``vision``); None when it is not installed there or the server cannot be
        asked."""
        try:
            models = await self.installed_models(server, capabilities=True)
        except UpstreamError:
            return None
        found = next((m for m in models if m["name"] == model), None)
        return None if found is None else "vision" in found["capabilities"]

    async def uses_tools(self, model: str, server: str | None) -> bool | None:
        """Whether ``model`` on ``server`` can be given tools (its capabilities have
        ``tools``); None when that cannot be told: it is not installed there, the
        server cannot be asked, or it lists no capabilities at all (an older Ollama)."""
        try:
            models = await self.installed_models(server, capabilities=True)
        except UpstreamError:
            return None
        found = next((m for m in models if m["name"] == model), None)
        if found is None or not found["capabilities"]:
            return None
        return "tools" in found["capabilities"]

    async def list_models(self, server: str | None = None) -> list[str]:
        """The names of the models installed on one Ollama server, in the order it
        lists them."""
        return [m["name"] for m in await self.installed_models(server)]

    async def describe_models(self, server: str | None = None) -> list[dict[str, Any]]:
        """The models installed on one Ollama server with what helps to choose one
        (see ``_installed_model``), each with ``loaded``: whether the server has it in
        memory now (``/api/ps``). Both lists are asked for at the same time. When the
        loaded models cannot be had, none is marked; the listing still stands."""

        async def loaded() -> set[str]:
            try:
                return {m["name"] for m in await self.loaded_memory(server)}
            except UpstreamError as e:
                logger.info(f"Not marking the loaded models of {server}: {e}")
                return set()

        models, names = await asyncio.gather(
            self.installed_models(server, capabilities=True), loaded()
        )
        return [{**m, "loaded": m["name"] in names} for m in models]

    async def list_all_models(
        self, *, details: bool = False
    ) -> dict[str, list[str] | list[dict[str, Any]] | UpstreamError]:
        """Each Ollama server's models, by name in the configured order, or why they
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

        listings = await asyncio.gather(*(one(name) for name in self.ollama))
        return dict(zip(self.ollama, listings, strict=True))

    async def resolve_server(self, model: str, stored: str | None) -> str:
        """The server a session's ``model`` runs on: the ``stored`` one while it is
        configured, else the first server that lists the model, else the first server
        (whose "model not available" error then says what is wrong).

        Sessions from before several servers could be configured have none stored,
        and a stored server can have been removed from the configuration since.
        """
        if stored in self.ollama:
            return stored
        if len(self.ollama) > 1:
            for name, models in (await self.list_all_models()).items():
                if isinstance(models, list) and model in models:
                    return name
        return self.first_server

    async def list_voices(self, server: str | None = None) -> list[str]:
        """Voices offered by one Chatterbox server."""
        url = f"{self.chatterbox_url(server)}/v1/audio/voices"
        body = await self._request("GET", url, LIST_TIMEOUT, headers=NO_KEEP_ALIVE)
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
        """
        if preferred and len(self.ollama) == 1:
            return preferred, self.first_server
        listings = await self.list_all_models()
        reachable = {name: m for name, m in listings.items() if isinstance(m, list)}
        if preferred:
            found = (name for name, models in reachable.items() if preferred in models)
            return preferred, next(found, None)
        for name, models in reachable.items():
            if models:
                return models[0], name
        if reachable:
            raise UpstreamError("Ollama has no models installed", "empty")
        raise next(iter(listings.values()))  # no server answered: why the first did not

    async def resolve_voice(self, preferred: str | None, server: str | None = None) -> str:
        """``preferred`` if set, else the first voice Chatterbox server ``server``
        lists."""
        if preferred:
            return preferred
        voices = await self.list_voices(server)
        if not voices:
            raise UpstreamError("Chatterbox lists no voices", "empty")
        return voices[0]

    async def voice_on(
        self, server: str, voice: str, preferred: str | None = None
    ) -> tuple[str, str | None]:
        """The voice a session that speaks with ``voice`` gets when it moves to
        Chatterbox server ``server``, and why it cannot move there, if so.

        Voices belong to a server, so one that ``server`` does not offer gives way to
        ``preferred`` (the configured default voice) if it is there, else to the
        first voice it lists. A server that cannot be asked right now does not block
        the move: the voice stays, and the call says what is wrong. One that offers
        no voices does.
        """
        try:
            voices = await self.list_voices(server)
        except UpstreamError as e:
            logger.info(f"Not checking the voices of {server}: not available: {e}")
            return voice, None
        if voice in voices:
            return voice, None
        if not voices:
            return voice, explain(UpstreamError("no voices", "empty"), self.voice_service(server))
        return (preferred if preferred in voices else voices[0]), None

    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        limit: float,
        server: str | None = None,
        *,
        context_size: int,
        keep_alive: int,
        think: bool | None,
        reply_tokens: int | None = None,
        tools: list[dict] | None = None,
    ) -> str:
        """A one-off chat completion on Ollama's native API, not streamed; the reply text.

        Used for side requests such as summarisation, apart from the call's own LLM.
        ``limit`` bounds the whole request, in seconds. Any reasoning comes apart from
        the text (``message.thinking``) and is dropped. ``reply_tokens`` caps the reply
        (Ollama's ``num_predict``).

        ``tools`` are sent as a reply request of the call sends them, so that the
        prompt starts as the call's did; a tool the model calls in its answer is never
        run, and the answer is only its text.
        """
        url = f"{self.ollama_url(server)}/api/chat"
        body = ollama_body(
            model, context_size, keep_alive, think=think, messages=messages, stream=False
        )
        if tools:
            body["tools"] = tools
        if reply_tokens:
            body["options"]["num_predict"] = reply_tokens
        reply = await self._request("POST", url, limit, json=body)
        try:
            content = reply["message"]["content"]
        except (TypeError, KeyError) as e:
            raise UpstreamError(f"unexpected /api/chat response: {e!r}") from e
        if not isinstance(content, str):
            raise UpstreamError("unexpected /api/chat response: content is not text")
        logger.info(f"Ollama chat on {model} ({server or self.first_server}): {usage(reply)}")
        return content

    async def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        server: str | None,
        *,
        context_size: int,
        keep_alive: int,
        think: bool | None,
        tools: list[dict] | None = None,
    ) -> AsyncIterator[dict]:
        """A streamed chat completion on Ollama's native API: each piece of the answer
        as Ollama sends it (``message.content``, ``message.thinking``,
        ``message.tool_calls`` when ``tools`` were sent; the last one has ``done`` and
        the token counts). Raises ``UpstreamError`` on failure, also for an error
        Ollama reports in the middle of the answer.

        Leaving the iteration early (an interruption) closes the connection, which
        makes Ollama stop generating.
        """
        url = f"{self.ollama_url(server)}/api/chat"
        body = ollama_body(
            model, context_size, keep_alive, think=think, messages=messages, stream=True
        )
        if tools:
            body["tools"] = tools
        try:
            async with self.client.stream(
                "POST", url, json=body, timeout=OLLAMA_CHAT_TIMEOUT
            ) as response:
                if response.is_error:
                    await response.aread()
                    response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.strip():
                        yield _chat_piece(url, line)
        except httpx.HTTPError as e:
            raise self._failed("POST", url, e) from e

    async def warm_up_ollama(
        self, model: str, server: str | None, *, context_size: int, keep_alive: int
    ) -> None:
        """Load ``model`` into memory with ``context_size`` for ``keep_alive``: a
        generate request without a prompt does only that, and leaves the cache of a
        model already loaded with that size alone.

        It sends no ``think``: nothing is written, so it would change nothing, and
        asking a model Ollama does not list as able to reason to would get the
        warm-up refused."""
        url = f"{self.ollama_url(server)}/api/generate"
        body = ollama_body(model, context_size, keep_alive, think=None, stream=False)
        started = time.monotonic()
        await self._request("POST", url, OLLAMA_WARMUP_TIMEOUT, json=body)
        # Ollama reports no load time for a request without a prompt.
        logger.info(
            f"Ollama warm-up of {model} ({server or self.first_server}), context "
            f"{context_size}: ready in {time.monotonic() - started:.1f}s"
        )

    async def warm_up_chatterbox(self, voice: str, server: str | None = None) -> None:
        """Synthesize one word so a stopped TTS server starts and loads its model."""
        url = f"{self.chatterbox_url(server)}/v1/audio/speech"
        body = {"model": "chatterbox", "input": WARMUP_TEXT, "voice": voice}
        await self._request("POST", url, self.tts_timeout, json=body, headers=NO_KEEP_ALIVE)

    async def warm_up_model(
        self, model: str, server: str | None, *, context_size: int, keep_alive: int
    ) -> str | None:
        """Load ``model`` on Ollama server ``server`` with ``context_size`` for
        ``keep_alive``. None if it answered, else a message saying why not."""
        try:
            await self.warm_up_ollama(
                model, server, context_size=context_size, keep_alive=keep_alive
            )
        except UpstreamError as e:
            logger.warning(f"Warm-up of {model} on {server or self.first_server} failed: {e}")
            return explain(e, self.service(server), model)
        return None

    async def warm_up_voice(self, voice: str, server: str | None = None) -> str | None:
        """Start Chatterbox server ``server`` with ``voice``. None if it answered,
        else why not."""
        try:
            await self.warm_up_chatterbox(voice, server)
        except UpstreamError as e:
            where = server or self.first_voice_server
            logger.warning(f"Warm-up of Chatterbox on {where} failed: {e}")
            return explain(e, self.voice_service(server), voice)
        return None

    async def loaded_context(self, model: str, server: str | None) -> int | None:
        """The context size Ollama loaded ``model`` with, from its list of loaded
        models (``/api/ps``); None if it is not loaded or cannot be asked.

        It can be smaller than asked for: Ollama gives a model no more than it was
        made for.
        """
        url = f"{self.ollama_url(server)}/api/ps"
        try:
            body = await self._request("GET", url, LIST_TIMEOUT)
            for entry in body["models"]:
                if model in (entry.get("name"), entry.get("model")):
                    size = entry.get("context_length")
                    return size if isinstance(size, int) and size > 0 else None
        except (UpstreamError, TypeError, KeyError) as e:
            logger.info(f"Cannot tell the context size {model} was loaded with: {e!r}")
        return None

    async def loaded_models(self, server: str | None) -> list[str]:
        """The models Ollama server ``server`` has loaded (``/api/ps``)."""
        url = f"{self.ollama_url(server)}/api/ps"
        body = await self._request("GET", url, LIST_TIMEOUT)
        try:
            return [entry.get("name") or entry["model"] for entry in body["models"]]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/ps response: {e!r}") from e

    async def loaded_memory(self, server: str | None) -> list[dict[str, Any]]:
        """What Ollama server ``server`` has loaded (``/api/ps``): each model's name,
        the memory it holds (``size``, bytes) and how much of it is graphics memory
        (``vram``), its context size and the seconds until it is unloaded
        (``expires_in``: -1 for no limit). A value Ollama does not report is None."""
        url = f"{self.ollama_url(server)}/api/ps"
        body = await self._request("GET", url, HEALTH_TIMEOUT)
        now = datetime.now(UTC)
        try:
            return [_loaded_model(entry, now) for entry in body["models"]]
        except (TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"unexpected /api/ps response: {e!r}") from e

    async def memory_all(self) -> dict[str, list[dict[str, Any]] | UpstreamError]:
        """Each Ollama server's loaded models (``loaded_memory``), by name in the
        configured order, or why they could not be had. The servers are asked at the
        same time, with a short timeout, and one that is down hides none of the others."""

        async def one(name: str) -> list[dict[str, Any]] | UpstreamError:
            try:
                return await self.loaded_memory(name)
            except UpstreamError as e:
                logger.info(f"Listing the loaded models of {name} failed: {e}")
                return e

        answers = await asyncio.gather(*(one(name) for name in self.ollama))
        return dict(zip(self.ollama, answers, strict=True))

    async def unload(self, model: str, server: str | None) -> None:
        """Unload ``model`` from Ollama server ``server`` now. A generate request
        without a prompt and with no time to keep the model does only that; it loads
        nothing that is not loaded."""
        url = f"{self.ollama_url(server)}/api/generate"
        body = {"model": model, "keep_alive": 0, "stream": False}
        await self._request("POST", url, OLLAMA_UNLOAD_TIMEOUT, json=body)
        logger.info(f"Ollama unloaded {model} ({server or self.first_server})")

    async def release(self, model: str, server: str | None) -> bool:
        """Unload ``model`` from ``server`` when a session leaves it; whether that
        worked. A failure is only logged: it must not stop the switch."""
        try:
            await self.unload(model, server)
        except UpstreamError as e:
            logger.warning(f"Unloading {model} from {server or self.first_server} failed: {e}")
            return False
        return True

    async def unload_all(self) -> dict[str, tuple[list[str], UpstreamError | None]]:
        """Unload every model each Ollama server has loaded, whoever loaded it. By
        server name, in the configured order: the models unloaded, and why not all
        of them could be (or the list could not be had), if so. The servers are asked
        at the same time."""

        async def one(name: str) -> tuple[list[str], UpstreamError | None]:
            try:
                loaded = await self.loaded_models(name)
            except UpstreamError as e:
                logger.warning(f"Listing the loaded models of {name} failed: {e}")
                return [], e
            unloaded: list[str] = []
            failed: UpstreamError | None = None
            for model in loaded:
                try:
                    await self.unload(model, name)
                    unloaded.append(model)
                except UpstreamError as e:
                    logger.warning(f"Unloading {model} from {name} failed: {e}")
                    failed = failed or e
            return unloaded, failed

        results = await asyncio.gather(*(one(name) for name in self.ollama))
        return dict(zip(self.ollama, results, strict=True))

    async def check_model(self, model: str, server: str | None) -> str | None:
        """Whether ``model`` is installed on Ollama server ``server`` or, without one,
        on any of them. A message saying it is not, or None.

        A server that cannot be asked right now does not block the change: it is only
        checked when it answers.
        """
        names = [server] if server else list(self.ollama)
        answered = True
        for name in names:
            try:
                if model in await self.list_models(name):
                    return None
            except UpstreamError as e:
                logger.info(f"Not checking the model {model!r} on {name}: not available: {e}")
                answered = False
        if not answered:
            return None
        where = "Ollama" if len(self.ollama) == 1 else (server or "any Ollama server")
        return f"The model “{model}” is not available on {where}."

    async def check_voice(self, voice: str, server: str | None = None) -> str | None:
        """Whether Chatterbox server ``server`` offers ``voice``, like ``check_model``."""
        where = server or self.first_voice_server
        try:
            available = await self.list_voices(server)
        except UpstreamError as e:
            logger.info(f"Not checking the voice {voice!r}: {where} not available: {e}")
            return None
        if voice not in available:
            name = "Chatterbox" if len(self.chatterbox) == 1 else where
            return f"The voice “{voice}” is not available on {name}."
        return None


def usage(reply: dict) -> str:
    """The token counts and times of a finished Ollama request, for the log."""

    def seconds(key: str) -> float:
        return (reply.get(key) or 0) / 1e9  # Ollama reports nanoseconds

    # How many of the prompt's tokens came from the cache, when Ollama says.
    cached = reply.get("prompt_eval_cached_count")
    from_cache = f" ({cached} of them cached)" if isinstance(cached, int) else ""
    return (
        f"{reply.get('prompt_eval_count')} prompt tokens{from_cache} in "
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
