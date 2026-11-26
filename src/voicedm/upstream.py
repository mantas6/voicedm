"""Access to the upstream services: Ollama and the Chatterbox TTS server."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from loguru import logger

HEALTH_TIMEOUT = 3.0
LIST_TIMEOUT = 10.0
# Loading a large model into memory can take minutes on a cold Ollama.
OLLAMA_WARMUP_TIMEOUT = 300.0
WARMUP_TEXT = "Hi."


OLLAMA = "the language model server (Ollama)"
CHATTERBOX = "the voice server (Chatterbox)"


class UpstreamError(RuntimeError):
    """An upstream request failed or returned something unusable.

    ``kind`` says how: ``unreachable`` (no connection), ``timeout``, ``status`` (an
    HTTP error status, in ``status``, with the server's own message in ``detail``) or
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


def explain(error: UpstreamError, service: str, what: str = "") -> str:
    """A message for the page about a failed request to ``service`` (``OLLAMA``, an
    ``ollama_service``, or ``CHATTERBOX``). ``what`` names the model or voice the
    request was for."""
    ollama = service.startswith(OLLAMA)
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
    return f"{service[0].upper()}{service[1:]} sent an answer that could not be used."


class Upstreams:
    """Thin client for the Ollama servers and Chatterbox over one shared
    ``httpx.AsyncClient``.

    ``ollama`` maps each Ollama server's name (see ``config.server_name``) to its base
    URL, in the configured order. Methods for one Ollama server take its name; None
    means the first one.
    """

    def __init__(
        self,
        ollama: dict[str, str],
        chatterbox_url: str,
        client: httpx.AsyncClient,
        tts_timeout: float = 120.0,
    ) -> None:
        if not ollama:
            raise ValueError("at least one Ollama server is needed")
        self.ollama = {name: url.rstrip("/") for name, url in ollama.items()}
        self.chatterbox_url = chatterbox_url.rstrip("/")
        self.client = client
        self.tts_timeout = tts_timeout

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

    async def _request(self, method: str, url: str, limit: float, **kwargs: Any) -> Any:
        """Send a request and return its JSON body, raising ``UpstreamError`` on failure."""
        # httpx timeouts apply per phase; asyncio.timeout bounds the whole request.
        try:
            async with asyncio.timeout(limit):
                response = await self.client.request(method, url, timeout=limit, **kwargs)
                response.raise_for_status()
        except TimeoutError as e:
            raise UpstreamError(f"{method} {url}: timed out after {limit:g}s", "timeout") from e
        except httpx.HTTPStatusError as e:
            status, detail = e.response.status_code, error_detail(e.response)
            raise UpstreamError(
                f"{method} {url}: HTTP {status}: {detail}", "status", status, detail
            ) from e
        except httpx.TransportError as e:
            kind = "timeout" if isinstance(e, httpx.TimeoutException) else "unreachable"
            raise UpstreamError(f"{method} {url}: {e!r}", kind) from e
        except httpx.HTTPError as e:
            raise UpstreamError(f"{method} {url}: {e!r}") from e
        if response.headers.get("content-type", "").startswith("application/json"):
            try:
                return response.json()
            except ValueError as e:
                raise UpstreamError(f"{method} {url}: invalid JSON: {e}") from e
        return None

    async def _reachable(self, url: str) -> bool:
        timeout = HEALTH_TIMEOUT
        try:
            async with asyncio.timeout(timeout):
                response = await self.client.get(url, timeout=timeout)
        except (httpx.HTTPError, TimeoutError):
            return False
        return response.is_success

    async def ollama_ok(self, server: str | None = None) -> bool:
        return await self._reachable(f"{self.ollama_url(server)}/api/tags")

    async def chatterbox_ok(self) -> bool:
        return await self._reachable(f"{self.chatterbox_url}/v1/audio/voices")

    async def ollama_health(self) -> dict[str, bool]:
        """Whether each Ollama server answers, by name."""
        answers = await asyncio.gather(*(self.ollama_ok(name) for name in self.ollama))
        return dict(zip(self.ollama, answers, strict=True))

    async def health(self) -> tuple[dict[str, bool], dict[str, bool]]:
        """Which upstreams answer, and which Ollama servers, by name. ``ollama`` is
        true while at least one Ollama server answers: a session can then be moved to
        a model there, while a call on a server that is down still fails."""
        servers, chatterbox = await asyncio.gather(self.ollama_health(), self.chatterbox_ok())
        return {"ollama": any(servers.values()), "chatterbox": chatterbox}, servers

    async def list_models(self, server: str | None = None) -> list[str]:
        """The models installed on one Ollama server, in the order it lists them."""
        url = f"{self.ollama_url(server)}/api/tags"
        body = await self._request("GET", url, LIST_TIMEOUT)
        try:
            return [m["name"] for m in body["models"]]
        except (TypeError, KeyError) as e:
            raise UpstreamError(f"unexpected /api/tags response: {e!r}") from e

    async def list_all_models(self) -> dict[str, list[str] | UpstreamError]:
        """Each Ollama server's models, by name in the configured order, or why they
        could not be listed. The servers are asked at the same time, and one that is
        down does not hide the others."""

        async def one(name: str) -> list[str] | UpstreamError:
            try:
                return await self.list_models(name)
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

    async def list_voices(self) -> list[str]:
        """Voices offered by the Chatterbox server."""
        url = f"{self.chatterbox_url}/v1/audio/voices"
        body = await self._request("GET", url, LIST_TIMEOUT)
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
    ) -> str:
        """A one-off chat completion on Ollama's native API, not streamed; the reply text.

        Used for side requests such as summarisation, apart from the call's own LLM.
        ``limit`` bounds the whole request, in seconds.
        """
        url = f"{self.ollama_url(server)}/api/chat"
        body = {"model": model, "messages": messages, "stream": False}
        reply = await self._request("POST", url, limit, json=body)
        try:
            content = reply["message"]["content"]
        except (TypeError, KeyError) as e:
            raise UpstreamError(f"unexpected /api/chat response: {e!r}") from e
        if not isinstance(content, str):
            raise UpstreamError("unexpected /api/chat response: content is not text")

        def seconds(key: str) -> float:
            return (reply.get(key) or 0) / 1e9  # Ollama reports nanoseconds

        logger.info(
            f"Ollama chat on {model} ({server or self.first_server}): "
            f"{reply.get('prompt_eval_count')} prompt tokens in "
            f"{seconds('prompt_eval_duration'):.1f}s, {reply.get('eval_count')} reply tokens "
            f"in {seconds('eval_duration'):.1f}s, {seconds('total_duration'):.1f}s in total"
        )
        return content

    async def warm_up_ollama(self, model: str, server: str | None = None) -> None:
        """Load ``model`` into memory: a generate request without a prompt does only that."""
        url = f"{self.ollama_url(server)}/api/generate"
        await self._request(
            "POST", url, OLLAMA_WARMUP_TIMEOUT, json={"model": model, "stream": False}
        )

    async def warm_up_chatterbox(self, voice: str) -> None:
        """Synthesize one word so a stopped TTS server starts and loads its model."""
        url = f"{self.chatterbox_url}/v1/audio/speech"
        body = {"model": "chatterbox", "input": WARMUP_TEXT, "voice": voice}
        await self._request("POST", url, self.tts_timeout, json=body)

    async def warm_up_one(self, name: str, what: str, server: str | None = None) -> str | None:
        """Warm ``name`` ("ollama" with model ``what`` on Ollama server ``server``, or
        "chatterbox" with voice ``what``). None if it answered, else a message saying
        why not."""
        try:
            if name == "ollama":
                await self.warm_up_ollama(what, server)
            else:
                await self.warm_up_chatterbox(what)
        except UpstreamError as e:
            logger.warning(f"Warm-up of {name} failed: {e}")
            return explain(e, self.service(server) if name == "ollama" else CHATTERBOX, what)
        return None

    async def warm_up(self, model: str, voice: str, server: str | None = None) -> dict[str, bool]:
        """Warm both services concurrently; report which ones answered."""
        ollama, chatterbox = await asyncio.gather(
            self.warm_up_one("ollama", model, server), self.warm_up_one("chatterbox", voice)
        )
        return {"ollama": ollama is None, "chatterbox": chatterbox is None}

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
