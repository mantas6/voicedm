"""Tools the chat model can call: each one is one HTTP request the server makes.

A tool has a name the model calls it by, a description the model reads to decide
when to use it, a method and URL, the parameters the model fills in, optional headers
(for API keys) and a switch. They are set in the page (Settings, Tools), stored in
SQLite, and the same for every session. One switch of the app as a whole
(``app_settings.tools``) stops them all without changing each tool's own switch, and
the server can have the whole feature off (``VOICEDM_TOOLS=off``).

The model's arguments go into the request as the tool says (``build_request``): a
parameter named in the URL as ``{name}`` is put there, URL-encoded; the others go in
the query string for GET and DELETE, and in a JSON body for POST, PUT and PATCH.
Nothing else is sent: no header but the tool's own, a fixed User-Agent, and the
content type of a JSON body. The answer's text is what the model gets
(``call_tool``), within fixed limits: ``TOOL_TIMEOUT`` seconds, at most
``READ_BYTES`` of the answer read and ``RESULT_CHARS`` characters of it given to the
model, which is told when it was cut. An answer that is not text is not read; an HTTP
error, a failed connection or a redirect to another host is a short plain result the
model can relay, never an exception.

The definitions the model is sent (``ToolSet.definitions``) are part of the prompt,
near its start: they are built the same way every time, tools sorted by name and
parameters in their order, so the prompt keeps the same bytes from one request to the
next and Ollama's cache holds (see the plan, Tools).

Header values are secrets: the API never gives them back, and neither they, the
arguments nor the answers are logged (only a tool's name, method, status, time and
size).
"""

from __future__ import annotations

import asyncio
import codecs
import json
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlencode, urlsplit, urlunsplit

import httpx
from loguru import logger

from voicedm import __version__

# Methods a tool can use; GET first, the default.
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
# Methods whose other parameters go in the query string; the rest send a JSON body.
QUERY_METHODS = ("GET", "DELETE")
# Parameter types, as the API and page name them, and as JSON schema names them.
PARAMETER_TYPES = {"text": "string", "number": "number", "boolean": "boolean"}

# Seconds a tool has to answer, connecting included.
TOOL_TIMEOUT = 10.0
# Bytes of an answer read at most. A character takes at most four bytes in UTF-8, so
# this always fills ``RESULT_CHARS``.
READ_BYTES = 16 * 1024
# Characters of an answer the model gets at most: about a thousand tokens, a quarter
# of the smallest context size a session can have.
RESULT_CHARS = 4000
# Characters of an error answer's text given with its status.
ERROR_CHARS = 300
# Redirects followed at most, and only to the same scheme, host and port.
MAX_REDIRECTS = 3
# Rounds of tool calls run in one reply; after that, calls are answered "not run"
# and the model is asked once more (see ``ollama_llm``).
MAX_TOOL_ROUNDS = 3
# Tools run at most in one round (one answer of the model); more are "not run".
MAX_CALLS_PER_ROUND = 4

# Limits of what a tool can be set to.
NAME_LENGTH = 64
DESCRIPTION_LENGTH = 1000
URL_LENGTH = 2000
MAX_PARAMETERS = 20
PARAMETER_DESCRIPTION_LENGTH = 500
MAX_HEADERS = 20
HEADER_NAME_LENGTH = 100
HEADER_VALUE_LENGTH = 4000
MAX_TOOLS = 50

# Who makes the request, honestly.
USER_AGENT = f"voicedm/{__version__} (tool call)"

NAME = re.compile(r"[A-Za-z0-9_]+")
# A placeholder in a URL: ``{name}``.
PLACEHOLDER = re.compile(r"\{([^{}]*)\}")
# An HTTP header name (a token, RFC 9110).
HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
# Headers the server sets itself, or that would change how the request is sent.
RESERVED_HEADERS = frozenset(
    ("host", "content-length", "transfer-encoding", "connection", "user-agent", "te", "upgrade")
)
# Media types read as text besides ``text/*``.
TEXT_SUBTYPES = ("json", "xml", "yaml", "x-yaml", "javascript", "ecmascript", "x-ndjson", "ndjson")

# What the model gets when its call could not be completed in this reply.
INTERRUPTED = (
    "The call was interrupted before its answer came: the request had been sent and may "
    "have taken effect."
)
ROUNDS_USED = (
    f"Not run: this reply has used tools {MAX_TOOL_ROUNDS} times already. Answer with "
    "what you have."
)
TOO_MANY_CALLS = f"Not run: at most {MAX_CALLS_PER_ROUND} tools are run at a time."

# What became of a call (``ToolResult.outcome``).
OK = "ok"  # the tool answered with text (2xx)
ERROR = "error"  # the tool answered with an HTTP error, or a redirect not followed
FAILED = "failed"  # no answer: unreachable, timed out
REFUSED = "refused"  # the answer was not text
NOT_RUN = "not-run"  # nothing was sent: unknown tool, bad arguments, limits
CUT_OFF = "interrupted"  # the reply was interrupted while the tool ran


class ToolInvalid(ValueError):
    """A tool as given cannot be saved: ``message`` says why, in plain words."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ArgumentProblem(ValueError):
    """The model's arguments do not fit the tool; the message is its result."""


@dataclass(frozen=True)
class Parameter:
    name: str
    type: str = "text"  # one of ``PARAMETER_TYPES``
    description: str = ""
    required: bool = False

    def schema(self) -> dict[str, Any]:
        """The parameter as JSON schema, as the model reads it."""
        schema: dict[str, Any] = {"type": PARAMETER_TYPES[self.type]}
        if self.description:
            schema["description"] = self.description
        return schema

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "required": self.required,
        }


@dataclass(frozen=True)
class Tool:
    """A tool as it is used: ``headers`` hold the values (secrets)."""

    name: str
    url: str
    method: str = "GET"
    description: str = ""
    parameters: tuple[Parameter, ...] = ()
    headers: tuple[tuple[str, str], ...] = ()
    enabled: bool = True
    id: int | None = None

    def placeholders(self) -> list[str]:
        return PLACEHOLDER.findall(self.url)

    def definition(self) -> dict[str, Any]:
        """The tool as Ollama's ``tools`` take it; the same bytes every time for the
        same tool, so the prompt stays as it was."""
        function: dict[str, Any] = {"name": self.name}
        if self.description:
            function["description"] = self.description
        function["parameters"] = {
            "type": "object",
            "properties": {p.name: p.schema() for p in self.parameters},
            "required": [p.name for p in self.parameters if p.required],
        }
        return {"type": "function", "function": function}


def sort_key(tool: Tool) -> tuple[str, str]:
    return (tool.name.lower(), tool.name)


@dataclass(frozen=True)
class ToolSet:
    """The tools a reply may use: the enabled ones, by name."""

    tools: tuple[Tool, ...]

    @classmethod
    def of(cls, tools: Iterable[Tool]) -> ToolSet | None:
        """The enabled ``tools``, or None if there are none."""
        enabled = sorted((t for t in tools if t.enabled), key=sort_key)
        return cls(tuple(enabled)) if enabled else None

    def get(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)

    @property
    def definitions(self) -> list[dict[str, Any]]:
        """What the requests send as ``tools``: sorted by name, so their order never
        depends on the order they were added or changed in."""
        return [t.definition() for t in self.tools]


def definitions_text(definitions: list[dict] | None) -> str:
    """The tools a request sends, as text: what they take of the context window,
    roughly, for the memory budget."""
    return json.dumps(definitions, ensure_ascii=False) if definitions else ""


# -- checking a tool --


def _text(value: Any, what: str, limit: int, *, required: bool = False) -> str:
    if not isinstance(value, str):
        raise ToolInvalid(f"{what} must be text.")
    value = value.strip()
    if required and not value:
        raise ToolInvalid(f"{what} is needed.")
    if len(value) > limit:
        raise ToolInvalid(f"{what} is too long: at most {limit} characters.")
    return value


def check_name(value: Any, what: str = "The name") -> str:
    name = _text(value, what, NAME_LENGTH, required=True)
    if not NAME.fullmatch(name):
        raise ToolInvalid(f"{what} may have only letters, digits and underscores (_), no spaces.")
    return name


def check_url(url: Any, parameters: Iterable[str]) -> str:
    """A tool's URL: http or https, with a host, no user name or password, and
    placeholders only for its parameters and only after the host."""
    url = _text(url, "The URL", URL_LENGTH, required=True)
    if any(c.isspace() for c in url):
        raise ToolInvalid("The URL may not have spaces in it.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ToolInvalid("The URL is not a valid address.") from None
    if parts.scheme not in ("http", "https"):
        raise ToolInvalid("The URL must start with http:// or https://.")
    if not parts.hostname:
        raise ToolInvalid("The URL needs a host, such as http://example.lan/.")
    if "{" in parts.netloc or "}" in parts.netloc:
        raise ToolInvalid("Parameters can go in the URL's path or query, not in its host.")
    if parts.username is not None or parts.password is not None:
        raise ToolInvalid("Put a user name or password in a header, not in the URL.")
    if port == 0:
        raise ToolInvalid("The URL's port must be a number from 1 to 65535.")
    names = set(parameters)
    rest = PLACEHOLDER.sub("", url)
    if "{" in rest or "}" in rest:
        raise ToolInvalid("A brace in the URL must enclose a parameter's name, as {city}.")
    for name in PLACEHOLDER.findall(url):
        if name not in names:
            raise ToolInvalid(f"The URL names {{{name}}}, which is not one of the parameters.")
    return url


def check_parameters(value: Any) -> tuple[Parameter, ...]:
    if not isinstance(value, list):
        raise ToolInvalid("The parameters must be a list.")
    if len(value) > MAX_PARAMETERS:
        raise ToolInvalid(f"A tool can have at most {MAX_PARAMETERS} parameters.")
    parameters: list[Parameter] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ToolInvalid("Each parameter needs a name and a type.")
        unknown = set(entry) - {"name", "type", "description", "required"}
        if unknown:
            raise ToolInvalid(f"A parameter has unknown fields: {', '.join(sorted(unknown))}.")
        name = check_name(entry.get("name"), "A parameter's name")
        kind = entry.get("type", "text")
        if kind not in PARAMETER_TYPES:
            raise ToolInvalid(f"The parameter {name} must be text, a number or yes/no.")
        description = _text(
            entry.get("description", ""), f"The description of {name}", PARAMETER_DESCRIPTION_LENGTH
        )
        required = entry.get("required", False)
        if not isinstance(required, bool):
            raise ToolInvalid(f"Whether {name} is required must be true or false.")
        if any(p.name == name for p in parameters):
            raise ToolInvalid(f"Two parameters are called {name}.")
        parameters.append(Parameter(name, kind, description, required))
    return tuple(parameters)


def check_headers(
    value: Any, stored: Iterable[tuple[str, str]] = ()
) -> tuple[tuple[str, str], ...]:
    """A tool's headers from ``value`` (a list of ``{"name", "value"}``). A value left
    out, null or blank keeps the one ``stored`` for that name (in any letter case);
    a new header needs one."""
    if not isinstance(value, list):
        raise ToolInvalid("The headers must be a list.")
    if len(value) > MAX_HEADERS:
        raise ToolInvalid(f"A tool can have at most {MAX_HEADERS} headers.")
    kept = {name.lower(): text for name, text in stored}
    headers: list[tuple[str, str]] = []
    for entry in value:
        if not isinstance(entry, Mapping):
            raise ToolInvalid("Each header needs a name and a value.")
        unknown = set(entry) - {"name", "value"}
        if unknown:
            raise ToolInvalid(f"A header has unknown fields: {', '.join(sorted(unknown))}.")
        name = _text(entry.get("name"), "A header's name", HEADER_NAME_LENGTH, required=True)
        if not HEADER_NAME.fullmatch(name):
            raise ToolInvalid(f"“{name}” is not a header name: use letters, digits and dashes.")
        if name.lower() in RESERVED_HEADERS:
            raise ToolInvalid(f"The header {name} is set by the server itself.")
        if any(n.lower() == name.lower() for n, _ in headers):
            raise ToolInvalid(f"The header {name} is there twice.")
        text = entry.get("value")
        if text is None or (isinstance(text, str) and not text.strip()):
            if name.lower() not in kept:
                raise ToolInvalid(f"The header {name} needs a value.")
            text = kept[name.lower()]
        elif not isinstance(text, str):
            raise ToolInvalid(f"The value of the header {name} must be text.")
        text = text.strip()
        if len(text) > HEADER_VALUE_LENGTH:
            raise ToolInvalid(
                f"The value of the header {name} is too long: at most {HEADER_VALUE_LENGTH} "
                "characters."
            )
        if any(c in text for c in "\r\n\0"):
            raise ToolInvalid(f"The value of the header {name} may not have line breaks.")
        headers.append((name, text))
    return tuple(headers)


def check_tool(fields: Mapping[str, Any], stored: Tool | None = None) -> Tool:
    """A tool from ``fields`` as the API takes them (a change of ``stored``, or a new
    tool); ``ToolInvalid`` with the reason in plain words if it cannot be saved."""
    base = stored or Tool(name="", url="")
    name = check_name(fields["name"]) if "name" in fields else base.name
    if not name:
        raise ToolInvalid("The name is needed.")
    description = (
        _text(fields["description"], "The description", DESCRIPTION_LENGTH)
        if "description" in fields
        else base.description
    )
    method = fields.get("method", base.method)
    if method not in METHODS:
        raise ToolInvalid(f"The method must be one of {', '.join(METHODS)}.")
    parameters = (
        check_parameters(fields["parameters"]) if "parameters" in fields else base.parameters
    )
    url = check_url(fields.get("url", base.url), (p.name for p in parameters))
    in_url = set(PLACEHOLDER.findall(url))
    for p in parameters:
        if p.name in in_url and not p.required:
            raise ToolInvalid(f"The parameter {p.name} is in the URL, so it must be required.")
    headers = base.headers
    if "headers" in fields:
        headers = check_headers(fields["headers"], base.headers)
    enabled = fields.get("enabled", base.enabled)
    if not isinstance(enabled, bool):
        raise ToolInvalid("Whether the tool is on must be true or false.")
    return Tool(
        name=name,
        url=url,
        method=method,
        description=description,
        parameters=parameters,
        headers=headers,
        enabled=enabled,
        id=base.id,
    )


def public(tool: Tool) -> dict[str, Any]:
    """A tool as the API gives it: its headers by name only, with whether a value is
    set, never the value."""
    return {
        "id": tool.id,
        "name": tool.name,
        "description": tool.description,
        "method": tool.method,
        "url": tool.url,
        "parameters": [p.as_dict() for p in tool.parameters],
        "headers": [{"name": name, "set": bool(value)} for name, value in tool.headers],
        "enabled": tool.enabled,
    }


# -- the request --


def _number_text(value: int | float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


def argument_text(value: Any) -> str:
    """A value as text in a URL or a query string."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return _number_text(value)
    return value


def coerce(parameter: Parameter, value: Any) -> Any:
    """The model's (or the page's) ``value`` as the parameter's type."""
    what = f"The parameter {parameter.name}"
    if parameter.type == "number":
        if isinstance(value, bool):
            raise ArgumentProblem(f"{what} must be a number.")
        if isinstance(value, (int, float)):
            return value
        if isinstance(value, str):
            text = value.strip()
            try:
                return int(text)
            except ValueError:
                pass
            try:
                number = float(text)
            except ValueError:
                raise ArgumentProblem(f"{what} must be a number, not “{value}”.") from None
            if number != number or number in (float("inf"), float("-inf")):
                raise ArgumentProblem(f"{what} must be a number, not “{value}”.")
            return number
        raise ArgumentProblem(f"{what} must be a number.")
    if parameter.type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes", "1"):
            return True
        if isinstance(value, str) and value.strip().lower() in ("false", "no", "0"):
            return False
        if isinstance(value, int) and value in (0, 1):
            return bool(value)
        raise ArgumentProblem(f"{what} must be true or false.")
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, int, float)):
        return argument_text(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class Prepared:
    """A tool's request with the arguments in it."""

    method: str
    url: str
    body: bytes | None
    headers: tuple[tuple[str, str], ...]


def build_request(tool: Tool, arguments: Mapping[str, Any] | None) -> Prepared:
    """The request ``tool`` makes for ``arguments``: placeholders in the URL filled in,
    URL-encoded; the other parameters in the query string (GET, DELETE) or a JSON
    body (the other methods), in the tool's order. Arguments the tool does not have
    are left out; ``ArgumentProblem`` for a required one missing or a value of the
    wrong type."""
    arguments = arguments or {}
    in_url = set(tool.placeholders())
    values: dict[str, Any] = {}
    for p in tool.parameters:
        value = arguments.get(p.name)
        # Nothing, or nothing for a value that is not free text or goes in the URL.
        if isinstance(value, str) and not value.strip() and (p.type != "text" or p.name in in_url):
            value = None
        if value is None:
            if p.required:
                raise ArgumentProblem(f"Not run: the parameter {p.name} is required.")
            continue
        values[p.name] = coerce(p, value)
    url = PLACEHOLDER.sub(lambda m: quote(argument_text(values[m.group(1)]), safe=""), tool.url)
    parts = urlsplit(url)
    rest = {name: value for name, value in values.items() if name not in in_url}
    body = None
    headers = [("User-Agent", USER_AGENT)]
    if tool.method in QUERY_METHODS:
        if rest:
            extra = urlencode([(name, argument_text(value)) for name, value in rest.items()])
            query = f"{parts.query}&{extra}" if parts.query else extra
            parts = parts._replace(query=query)
    elif rest:
        body = json.dumps(rest, ensure_ascii=False, separators=(",", ":")).encode()
        # A Content-Type of the tool's own takes its place.
        if not any(name.lower() == "content-type" for name, _ in tool.headers):
            headers.append(("Content-Type", "application/json"))
    url = urlunsplit(parts._replace(fragment=""))
    return Prepared(tool.method, url, body, (*headers, *tool.headers))


# -- the answer --


@dataclass
class ToolResult:
    """What became of a call: ``text`` is what the model gets."""

    text: str
    outcome: str
    status: int | None = None
    seconds: float = 0.0
    size: int = 0  # bytes of the answer read
    url: str | None = None  # the request's URL, for "Try it"
    method: str | None = None
    cut: bool = False

    def info(self) -> dict[str, Any]:
        """What the page shows of it besides the text."""
        return {
            "outcome": self.outcome,
            "status": self.status,
            "ms": round(self.seconds * 1000),
        }


def not_run(text: str) -> ToolResult:
    return ToolResult(text, NOT_RUN)


def is_text(content_type: str) -> bool | None:
    """Whether a media type is text the model can read; None when there is none."""
    media = content_type.split(";", 1)[0].strip().lower()
    if not media:
        return None
    kind, _, sub = media.partition("/")
    if kind == "text":
        return True
    return kind == "application" and (
        sub in TEXT_SUBTYPES or sub.endswith("+json") or sub.endswith("+xml")
    )


def charset(content_type: str) -> str:
    for part in content_type.split(";")[1:]:
        key, _, value = part.strip().partition("=")
        if key.strip().lower() == "charset" and value.strip():
            name = value.strip().strip('"')
            try:
                codecs.lookup(name)
            except LookupError:
                break
            return name
    return "utf-8"


def decode(data: bytes, content_type: str, complete: bool) -> str | None:
    """The text of an answer's bytes; an incomplete last character of a cut answer is
    left out. None when an answer without a content type is not text."""
    known = is_text(content_type)
    if known is None:
        if b"\0" in data:
            return None
        try:
            codecs.getincrementaldecoder("utf-8")("strict").decode(data, final=complete)
        except UnicodeDecodeError:
            return None
    decoder = codecs.getincrementaldecoder(charset(content_type))("replace")
    return decoder.decode(data, final=complete)


def compact_json(text: str, content_type: str) -> str:
    """JSON without the spaces and line breaks of pretty printing, which only cost the
    model tokens; anything else as it is."""
    media = content_type.split(";", 1)[0].strip().lower()
    if not (media.endswith("/json") or media.endswith("+json")):
        return text
    try:
        value = json.loads(text)
    except ValueError:
        return text
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def capped(text: str, complete: bool = True) -> tuple[str, bool]:
    """At most ``RESULT_CHARS`` of ``text``, and whether it was cut; the model is told
    where it was."""
    if complete and len(text) <= RESULT_CHARS:
        return text, False
    return (
        f"{text[:RESULT_CHARS]}\n[Cut here: the answer was longer than {RESULT_CHARS} characters.]",
        True,
    )


def one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def reason_of(error: httpx.HTTPError) -> str:
    """Why a request got no answer, in a few plain words."""
    if isinstance(error, httpx.ConnectTimeout):
        return "connecting timed out"
    if isinstance(error, httpx.ConnectError):
        text = str(error).lower()
        if "name" in text and ("resolv" in text or "known" in text or "service" in text):
            return "its host name could not be found"
        if "refused" in text:
            return "the connection was refused"
        return "no connection could be made"
    if isinstance(error, httpx.TimeoutException):
        return "it stopped answering"
    if isinstance(error, (httpx.RemoteProtocolError, httpx.ReadError)):
        return "the connection broke off"
    return "the request failed"


def same_origin(a: httpx.URL, b: httpx.URL) -> bool:
    return (a.scheme, a.host, a.port) == (b.scheme, b.host, b.port)


async def _send(
    client: httpx.AsyncClient, prepared: Prepared
) -> tuple[httpx.Response, bytes, bool] | ToolResult:
    """Send the request, following redirects to the same scheme, host and port only;
    the answer and at most ``READ_BYTES`` of its body (and whether that was all), or
    the result when it ends otherwise."""
    method, url, body = prepared.method, httpx.URL(prepared.url), prepared.body
    headers = list(prepared.headers)
    for _ in range(MAX_REDIRECTS + 1):
        request = client.build_request(method, url, content=body, headers=headers)
        response = await client.send(request, stream=True)
        try:
            location = response.headers.get("location")
            if response.is_redirect and location:
                target = url.join(location)
                if not same_origin(url, target):
                    return ToolResult(
                        f"The tool's address redirected to another host ({target.host}), "
                        "which is not followed.",
                        ERROR,
                        response.status_code,
                    )
                if response.status_code in (301, 302, 303) and method not in ("GET", "HEAD"):
                    method, body = "GET", None
                    headers = [(n, v) for n, v in headers if n.lower() != "content-type"]
                url = target
                continue
            if is_text(response.headers.get("content-type", "")) is False:
                return ToolResult(
                    f"The tool answered with {response.headers['content-type'].split(';')[0]}, "
                    "which is not text, so it was not read.",
                    REFUSED,
                    response.status_code,
                )
            data = bytearray()
            complete = True
            async for chunk in response.aiter_bytes():
                data += chunk
                if len(data) > READ_BYTES:
                    complete = False
                    del data[READ_BYTES:]
                    break
            return response, bytes(data), complete
        finally:
            await response.aclose()
    return ToolResult("The tool's address redirected too many times.", ERROR)


async def call_tool(
    tool: Tool,
    arguments: Mapping[str, Any] | None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    limit: float = TOOL_TIMEOUT,
) -> ToolResult:
    """Make the tool's request with ``arguments`` and give what the model gets of the
    answer. Never raises for anything the tool or the network does."""
    try:
        prepared = build_request(tool, arguments)
    except ArgumentProblem as e:
        return not_run(str(e))
    started = time.monotonic()
    result = await _call(prepared, transport, limit)
    result.seconds = time.monotonic() - started
    result.url, result.method = prepared.url, prepared.method
    status = f"HTTP {result.status}" if result.status is not None else result.outcome
    logger.info(
        f"Tool {tool.name}: {prepared.method} → {status} in {result.seconds:.2f}s, "
        f"{result.size} bytes{' (cut)' if result.cut else ''}"
    )
    return result


async def _call(
    prepared: Prepared, transport: httpx.AsyncBaseTransport | None, limit: float
) -> ToolResult:
    # A client of its own: no cookies kept between calls, no proxy or .netrc
    # credentials from the environment, and no redirect followed by itself.
    try:
        async with (
            asyncio.timeout(limit),
            httpx.AsyncClient(
                transport=transport, trust_env=False, follow_redirects=False, timeout=limit
            ) as client,
        ):
            sent = await _send(client, prepared)
    except TimeoutError:
        return ToolResult(f"The tool did not answer within {limit:g} seconds.", FAILED)
    except httpx.HTTPError as e:
        return ToolResult(f"The tool could not be reached: {reason_of(e)}.", FAILED)
    if isinstance(sent, ToolResult):
        return sent
    response, data, complete = sent
    content_type = response.headers.get("content-type", "")
    text = decode(data, content_type, complete)
    status = response.status_code
    if text is None:
        return ToolResult(
            "The tool answered with something that is not text, so it was not read.",
            REFUSED,
            status,
            size=len(data),
        )
    if status >= 400 or status < 200 or 300 <= status < 400:
        reason = f" {response.reason_phrase}" if response.reason_phrase else ""
        detail = one_line(text, ERROR_CHARS)
        return ToolResult(
            f"The tool answered with an error: HTTP {status}{reason}"
            + (f": {detail}" if detail else "."),
            ERROR,
            status,
            size=len(data),
        )
    if complete:
        text = compact_json(text, content_type)
    if not text.strip():
        return ToolResult(f"The tool answered with no text (HTTP {status}).", OK, status, size=0)
    text, cut = capped(text, complete)
    return ToolResult(text, OK, status, size=len(data), cut=cut)


# -- tools in a reply --


async def tool_set(store: Any) -> ToolSet | None:
    """The tools a reply may use now: the ones that are on, unless tools are off for
    the app as a whole (``Storage``'s ``app_settings``); None if there are none."""
    if not (await store.app_settings())["tools"]:
        return None
    return ToolSet.of(await store.list_tools())


@dataclass
class ToolRound:
    """One answer of the model within a reply that called tools: where its text
    starts and ends in the reply's text (``OllamaChatLLMService.written``), its
    calls as Ollama sent them, and each call's result (None until it has one)."""

    start: int
    end: int
    calls: list[dict[str, Any]]
    results: list[ToolResult | None]

    @property
    def done(self) -> bool:
        return all(r is not None for r in self.results)


def call_name(call: Mapping[str, Any]) -> str:
    function = call.get("function")
    name = function.get("name") if isinstance(function, Mapping) else None
    return name if isinstance(name, str) else ""


def call_arguments(call: Mapping[str, Any]) -> dict[str, Any]:
    """A call's arguments as a mapping: as Ollama gives them, or parsed from JSON
    text; an empty one for anything else."""
    function = call.get("function")
    arguments = function.get("arguments") if isinstance(function, Mapping) else None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return {}
    return dict(arguments) if isinstance(arguments, Mapping) else {}


def call_id(call: Mapping[str, Any]) -> str | None:
    value = call.get("id")
    return value if isinstance(value, str) and value else None


def result_message(call: Mapping[str, Any], result: ToolResult) -> dict[str, Any]:
    """The context message that answers ``call``: Ollama's ``tool`` role, with the
    tool's name and the call's id when it had one."""
    message: dict[str, Any] = {"role": "tool", "content": result.text, "tool_name": call_name(call)}
    if (ident := call_id(call)) is not None:
        message["tool_call_id"] = ident
    return message


def result_meta(call: Mapping[str, Any], result: ToolResult) -> dict[str, Any]:
    """What is stored with a tool's result besides its text, for the page and to
    rebuild the context: the tool's name, the call's id and arguments, and how the
    call went."""
    return {
        "name": call_name(call),
        "id": call_id(call),
        "arguments": call_arguments(call),
        **result.info(),
    }


def continues(messages: list[dict[str, Any]]) -> bool:
    """Whether a reply on ``messages`` goes on with the last of them: a reply cut off
    that is continued (see ``replies``), not one that called tools."""
    last = messages[-1] if messages else None
    return (
        last is not None
        and last.get("role") == "assistant"
        and isinstance(last.get("content"), str)
        and not last.get("tool_calls")
    )


def round_messages(
    messages: list[dict[str, Any]],
    rounds: list[ToolRound],
    texts: list[str],
    join: Any,
) -> list[dict[str, Any]]:
    """Add each round of tool calls to ``messages``, in place: the model's answer
    with its ``texts[i]`` and its calls, then a result for each call. A reply that
    goes on with the last message (``continues``) has its first round joined to it
    (``join(before, text)``, as ``replies.continued``); the messages added, the
    first of them that joined one, are returned."""
    added: list[dict[str, Any]] = []
    for i, (round_, text) in enumerate(zip(rounds, texts, strict=True)):
        if i == 0 and continues(messages):
            last = messages[-1]
            last["content"] = join(last["content"], text)
            last["tool_calls"] = round_.calls
            added.append(last)
        else:
            message = {"role": "assistant", "content": text, "tool_calls": round_.calls}
            messages.append(message)
            added.append(message)
        for call, result in zip(round_.calls, round_.results, strict=True):
            message = result_message(call, result or not_run(INTERRUPTED))
            messages.append(message)
            added.append(message)
    return added
