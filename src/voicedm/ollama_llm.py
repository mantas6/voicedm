"""The call's LLM service: Ollama's native streaming chat API (``/api/chat``).

Pipecat's own Ollama service talks to Ollama's OpenAI-compatible endpoint, which
ignores any context size. Ollama keeps one loaded copy of a model with one context
size and reloads it (seconds to minutes) for a request that asks for another, so
every request of a call has to send the session's size: only the native API takes
it (``options.num_ctx``). Each request also says how long Ollama keeps the model
loaded afterwards (``keep_alive``).

The service is a plain Pipecat LLM service: it answers each context frame with the
reply text between ``LLMFullResponseStartFrame`` and ``LLMFullResponseEndFrame``,
takes the model, system instruction, context size, keep-alive time and reasoning
setting from update-settings frames,
reports time to first byte, processing time and token usage, and pushes an error
frame when Ollama fails. An interruption cancels the request, which closes the
connection and makes Ollama stop generating.

The session's reasoning setting decides Ollama's ``think`` option: not sent (the
model reasons or not as it does by default), true or false (see ``think_option``).
A model that reasons sends its thinking apart from the answer (``message.thinking``).
It is neither spoken nor kept, as with the OpenAI-compatible endpoint before; it only
ends the time to first byte, which therefore counts until the first reasoning.
Reasoning a model writes into the answer text itself, between reasoning markers
(``<think>`` tags, or a model's own) or before a lone closing one, is taken out as
well (``InlineThinking``). The words of both are counted, and the page is sent the
count as it grows (``ReasoningCount``), never the reasoning itself.

A setting must never make a call fail: a ``think`` value Ollama refuses for a model
is sent once more without it and then left out for that model (``ThinkOption``).

With tools (see ``tools``), a reply may take several requests: while the model calls
tools, the words it said are spoken at once (``SpeakNowFrame``), the tools run, and
the request goes again with the calls and their results, all within the one reply
(``_process_context``). ``rounds`` holds the reply's rounds for the assistant
aggregator, which puts them into the context exactly as the requests sent them (see
``replies``). Every call kept has a result, also when the reply is cut off while a
tool runs (``_settle``); the request itself is not stopped then.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.errors import ErrorCategory, classify_http_status_code
from pipecat.utils.types import NOT_GIVEN, NotGiven

from voicedm.config import DEFAULT_CONTEXT_SIZE, DEFAULT_KEEP_ALIVE, DEFAULT_REASONING
from voicedm.replies import continued
from voicedm.tools import (
    CUT_OFF,
    INTERRUPTED,
    MAX_CALLS_PER_ROUND,
    MAX_TOOL_ROUNDS,
    ROUNDS_USED,
    TOO_MANY_CALLS,
    ToolResult,
    ToolRound,
    ToolSet,
    call_arguments,
    call_name,
    call_tool,
    not_run,
    result_meta,
    round_messages,
)
from voicedm.tts_chatterbox import SpeakNowFrame
from voicedm.upstream import (
    UpstreamError,
    Upstreams,
    think_option,
    think_refused,
    tools_refused,
    usage,
)

# async () -> the tools a reply may use (None: none), asked at the start of each reply
ToolSource = Callable[[], Awaitable[ToolSet | None]]


def reply_room(window: int) -> int:
    """Tokens of a context window kept free for the reply (and a model's reasoning),
    so a prompt never has to fill the window."""
    return window // 4


@dataclass(frozen=True)
class Counted:
    """How much of the context a finished request of a reply took, as Ollama counted.

    ``prompt`` is all the tokens the model read (the cached ones too), ``reply`` what
    it wrote, with its reasoning if it ``reasoned``: the next request carries both but
    the reasoning. ``asked`` is the context size the request sent, ``window`` what the
    model is known to have been loaded with (less, if it was made for less).
    """

    prompt: int
    reply: int
    reasoned: bool
    model: str
    server: str | None
    asked: int
    window: int


@dataclass
class OllamaChatSettings(LLMSettings):
    """Settings of ``OllamaChatLLMService``.

    Parameters:
        context_size: Tokens of context Ollama loads the model with (``num_ctx``).
        keep_alive: Seconds Ollama keeps the model loaded after a request, -1 for
            no limit (``keep_alive``).
        reasoning: Whether the model is asked to reason: "default", "on" or "off"
            (``think``, see ``think_option``).
    """

    context_size: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keep_alive: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reasoning: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


# (server, model, think value) -> why it is left out, as the page is told
Dropped = dict[tuple[str | None, str, bool], str]
# (server, model) of the models seen reasoning
Reasoned = set[tuple[str | None, str]]


def on_left_out(model: str) -> str:
    """The notice for a model whose server refused ``think: true``. The server only
    says that it does not take the option: such a model may still reason, through
    its template, when nothing is asked."""
    return (
        f"The server does not take Reasoning “On” for the model “{model}”, so the "
        "setting is left out and the model does what it does by default."
    )


def on_left_out_reasons(model: str) -> str:
    """The notice once such a model was seen reasoning all the same."""
    return (
        f"The server does not take Reasoning “On” for the model “{model}”, so the "
        "setting is left out; the model reasons anyway, as it does by default."
    )


class ThinkOption:
    """What a call sends as Ollama's ``think`` option for a model, given the
    session's reasoning setting, less what did not work for that model.

    A value Ollama refuses for a model (``think: true`` for one it does not list as
    able to reason) is not sent to that model on that server again, so no reply
    needs two requests; the refused request goes once more without it. Such a model
    may still reason by default, through its template: once a reply shows that it
    does, the page is told so. ``think: false`` is left out too for a model that
    reasoned in its answer text anyway: without the option, Ollama keeps its
    reasoning apart, where it is not spoken.

    The spoken replies and the side requests of a call share one, so they learn from
    each other. What was learnt is kept in ``dropped`` and ``reasoned``, which the
    bot shares between the calls of a server run: a model that reasons when asked
    not to would otherwise speak its reasoning in the first reply of every call.
    ``notify`` gets a message for the page once per call for each value left out,
    and again when what is known of it changes.
    """

    def __init__(
        self,
        notify: Callable[[str], None] | None = None,
        dropped: Dropped | None = None,
        reasoned: Reasoned | None = None,
    ) -> None:
        self.notify = notify or (lambda message: None)
        self._dropped: Dropped = {} if dropped is None else dropped
        self.reasoned: Reasoned = set() if reasoned is None else reasoned
        # (server, model, think value) -> the message this call was told of it
        self._told: dict[tuple[str | None, str, bool], str] = {}

    def value(
        self, reasoning: str, model: str, server: str | None, *, side: bool = False
    ) -> bool | None:
        """The ``think`` value to send to ``model`` on ``server`` (None: none)."""
        value = think_option(reasoning, side=side)
        key = (server, model, value)
        if value is None or key not in self._dropped:
            return value
        self._tell(key)
        return None

    def refused(self, error: Exception, value: bool | None, model: str, server: str | None) -> bool:
        """Whether ``error`` is Ollama refusing the ``value`` sent; if so, it is not
        sent to the model again and the request is to be made once more without it."""
        if value is None or not isinstance(error, UpstreamError) or not think_refused(error):
            return False
        logger.warning(f"Ollama refused think={value} for {model} on {server}: {error.detail}")
        if not value:
            message = (
                f"The server does not take Reasoning “Off” for the model “{model}”, so "
                "the setting is left out and the model does what it does by default."
            )
        elif (server, model) in self.reasoned:
            message = on_left_out_reasons(model)
        else:
            message = on_left_out(model)
        self._drop((server, model, value), message)
        return True

    def saw_reasoning(self, model: str, server: str | None) -> None:
        """``model`` reasoned in a reply. If its server did not take ``think: true``
        for it, the notice says from now on that it reasons all the same, and a call
        that was told otherwise is told again."""
        self.reasoned.add((server, model))
        key = (server, model, True)
        if key in self._dropped:
            self._dropped[key] = on_left_out_reasons(model)
            if key in self._told:
                self._tell(key)

    def ignored(self, model: str, server: str | None) -> None:
        """``model`` reasoned in its answer text although asked not to."""
        logger.warning(f"{model} on {server} reasoned in its answer although asked not to")
        self._drop(
            (server, model, False),
            f"The model “{model}” reasons even when asked not to, so the Reasoning setting "
            "is left out and its reasoning is kept apart, unspoken.",
        )

    def _drop(self, key: tuple[str | None, str, bool], message: str) -> None:
        self._dropped.setdefault(key, message)
        self._tell(key)

    def _tell(self, key: tuple[str | None, str, bool]) -> None:
        message = self._dropped[key]
        if self._told.get(key) != message:
            self._told[key] = message
            self.notify(message)


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
# The markers reasoning written into the text is found between: ``<think>`` tags, and
# those of a model whose template opens a "thought" channel. Ollama normally takes
# the second kind out itself, into ``message.thinking``.
REASONING_TAGS = ((THINK_OPEN, THINK_CLOSE), ("<|channel>thought", "<channel|>"))
CLOSING_TAGS = tuple(close for _, close in REASONING_TAGS)
ALL_TAGS = tuple(tag for pair in REASONING_TAGS for tag in pair)


def _tag_start(text: str, tags: tuple[str, ...]) -> int:
    """How many characters at the end of ``text`` may begin one of ``tags``."""
    for count in range(min(len(text), max(map(len, tags)) - 1), 0, -1):
        tail = text[-count:]
        if any(tag.startswith(tail) for tag in tags):
            return count
    return 0


class InlineThinking:
    """Takes reasoning out of a reply's text as it streams in.

    Ollama keeps a model's reasoning apart from its text when it understands the
    model's way of reasoning. What it leaves in the text is dropped here: anything
    between an opening marker and its closing one (see ``REASONING_TAGS``), and a
    closing marker that was never opened, with the text before it in the same piece.
    A model asked not to reason writes such a lone marker when its template closes
    an empty reasoning block and it reasons on regardless; what came before it in
    earlier pieces has gone on already, and ``unopened`` says that this happened.
    Text that may be the start of a marker is held back until the next piece shows
    whether it is one. ``on_reasoning`` gets each part of the text that is dropped as
    reasoning, without the markers.
    """

    def __init__(self, on_reasoning: Callable[[str], None] | None = None) -> None:
        self.on_reasoning = on_reasoning or (lambda text: None)
        self._held = ""
        self._closing: str | None = None  # the marker that ends the reasoning inside
        self.unopened = False

    def _reasoned(self, text: str) -> None:
        if text:
            self.on_reasoning(text)

    def feed(self, text: str) -> str:
        """The part of ``text`` (the next piece) that is answer."""
        text, self._held = self._held + text, ""
        kept: list[str] = []
        while text:
            if self._closing:
                end = text.find(self._closing)
                if end < 0:
                    cut = len(text) - _tag_start(text, (self._closing,))
                    self._reasoned(text[:cut])
                    self._held = text[cut:]
                    break
                self._reasoned(text[:end])
                text, self._closing = text[end + len(self._closing) :], None
                continue
            # The first marker in the text: (where, tag, the closing tag it opens)
            found = [
                (text.find(tag), tag, closing)
                for opening, closing in REASONING_TAGS
                for tag in (opening, closing)
                if tag in text
            ]
            if not found:
                cut = len(text) - _tag_start(text, ALL_TAGS)
                kept.append(text[:cut])
                self._held = text[cut:]
                break
            where, tag, closing = min(found, key=lambda hit: hit[0])
            if tag == closing:  # closes what was never opened
                self._reasoned(text[:where])
                self.unopened = True
            else:
                kept.append(text[:where])
                self._closing = closing
            text = text[where + len(tag) :]
        return "".join(kept)

    def flush(self) -> str:
        """What was held back at the end of the reply: text that was no marker after
        all. Reasoning that was never closed is dropped."""
        held, self._held = self._held, ""
        if self._closing:
            self._reasoned(held)
            return ""
        return held


# The shortest time between two counts of reasoned words sent to the page.
REASONING_REPORT_INTERVAL = 0.5


class ReasoningCount:
    """Counts the words a reply reasons, from pieces that may cut a word in two, and
    says when the page is due a new count.

    A word is a run of characters without white space that holds at least one
    letter or digit, so the bullets and dashes reasoning is often laid out with do
    not count. The first count goes at once, so the page shows the reasoning start;
    later ones at most every ``interval`` seconds, unless asked for at once (when the
    answer starts, and at the end of the reply).
    """

    def __init__(
        self,
        interval: float = REASONING_REPORT_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval = interval
        self.clock = clock
        self.words = 0
        self.started = False  # any reasoning came, if only white space or bullets
        self._counted = False  # the word being read is counted already
        self._sent: int | None = None
        self._sent_at = 0.0

    def add(self, text: str) -> None:
        """The next piece of reasoning."""
        if not text:
            return
        self.started = True
        for char in text:
            if char.isspace():
                self._counted = False
            elif not self._counted and char.isalnum():
                self.words += 1
                self._counted = True

    def due(self, now: bool = False) -> int | None:
        """The count to send the page, if one is due; ``now`` sends any new count
        without waiting for the interval."""
        if not self.started or self.words == self._sent:
            return None
        at = self.clock()
        if not now and self._sent is not None and at - self._sent_at < self.interval:
            return None
        self._sent, self._sent_at = self.words, at
        return self.words


# Fields of a chat message that Ollama takes besides its role and content: a reply's
# tool calls, and the tool and call a tool's result answers.
TOOL_FIELDS = ("tool_calls", "tool_name", "tool_call_id")


def ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat messages as Ollama's native API takes them: a role and text content, and
    the fields of tool calls and their results (``TOOL_FIELDS``) as they are."""
    result = []
    for message in messages:
        content = message.get("content") or ""
        if not isinstance(content, str):  # OpenAI-style parts: keep the text ones
            content = "".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            )
        converted: dict[str, Any] = {"role": message["role"], "content": content}
        for name in TOOL_FIELDS:
            if message.get(name):
                converted[name] = message[name]
        result.append(converted)
    return result


# The page's notice for a model that cannot be given tools.
def tools_left_out(model: str) -> str:
    return (
        f"The model “{model}” cannot use tools, so none are sent to it. Pick a model "
        "that can (its details say “tools”) to use them."
    )


class OllamaChatLLMService(LLMService):
    """Streams replies from Ollama's native ``/api/chat`` on one of the configured
    Ollama servers (``server``, a name from ``Upstreams``).

    The context size the model was really loaded with can be smaller than asked for;
    ``note_loaded_context`` records it, and ``window`` is what the current model and
    size really get. ``on_context_changed`` is called when a settings change gives
    the next request another context size, system instruction or model (whose
    context can be smaller). ``on_counted`` gets the token counts of each request of
    a reply that ended, when Ollama gave them; it must not block.
    """

    Settings = OllamaChatSettings
    _settings: OllamaChatSettings

    # Ollama ignores messages in the "developer" role; they are sent as the user's.
    supports_developer_role = False

    def __init__(
        self,
        *,
        upstreams: Upstreams,
        server: str | None = None,
        settings: OllamaChatSettings | None = None,
        think: ThinkOption | None = None,
        tools: ToolSource | None = None,
        on_tools_left_out: Callable[[str], None] | None = None,
        on_counted: Callable[[Counted], None] | None = None,
        **kwargs,
    ) -> None:
        store = OllamaChatSettings(
            model=None,
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            context_size=DEFAULT_CONTEXT_SIZE,
            keep_alive=DEFAULT_KEEP_ALIVE,
            reasoning=DEFAULT_REASONING,
        )
        if settings is not None:
            store.apply_update(settings)
        super().__init__(settings=store, **kwargs)
        self.upstreams = upstreams
        self.server = server
        self.think = think or ThinkOption()
        # (model, context size asked for) -> context size Ollama loaded it with
        self._loaded: dict[tuple[str, int], int] = {}
        # The text of the current (or last) reply as the model wrote it, without its
        # reasoning: what the context keeps of the reply (see ``replies``).
        self.written = ""
        # Ollama's token counts of the last reply request that ended (its prompt and
        # its reply), while the server's cache is known to hold the call's chat: None
        # before the first reply, after a change that alters the next request's start
        # or reloads the model, and after another request of the call took the cache
        # (a summary). A title request at the end of the call needs it (see naming).
        self.chat_cached: tuple[int, int] | None = None
        # The tools each reply may use, asked for at its start (None: no tools).
        self.tool_source = tools
        self.on_tools_left_out = on_tools_left_out or (lambda message: None)
        self.on_counted = on_counted or (lambda counted: None)
        # Whether the model reasoned in the current (or last) request of a reply.
        self._reasoned = False
        # The tools the last request sent (None: none), as sent: a request asked at
        # the end of the chat sends the same, so its prompt starts as the chat's.
        self.tools_sent: list[dict] | None = None
        # The rounds of tool calls of the current (or last) reply (see ``replies``).
        self.rounds: list[ToolRound] = []
        # Whether each model (server, name) can be given tools, once asked, and the
        # models told of as unable, this call.
        self._uses_tools: dict[tuple[str | None, str], bool | None] = {}
        self._told_no_tools: set[tuple[str | None, str]] = set()
        # Tool requests still running after the reply that made them was cut off:
        # they are not stopped (they may have taken effect), only no longer waited for.
        self._orphans: set[asyncio.Task] = set()
        # The call being run: (its round, its place there, the request's task).
        self._running: tuple[ToolRound, int, asyncio.Task] | None = None
        self._register_event_handler("on_context_changed")

    def can_generate_metrics(self) -> bool:
        return True

    @property
    def window(self) -> int:
        """Tokens of context the next request gets: the size asked for, or less if
        Ollama loaded the current model with less."""
        size = self._settings.context_size
        return min(size, self._loaded.get((self._settings.model, size), size))

    def note_loaded_context(self, model: str, asked: int, loaded: int) -> None:
        self._loaded[(model, asked)] = loaded

    async def _update_settings(self, delta: LLMSettings) -> dict[str, Any]:
        changed = await super()._update_settings(delta)
        if changed.keys() & {"context_size", "system_instruction", "model", "reasoning"}:
            self.chat_cached = None
        if changed.keys() & {"context_size", "system_instruction", "model"}:
            await self._call_event_handler("on_context_changed")
        return changed

    async def _request_messages(self, context: LLMContext) -> list[dict[str, str]]:
        params = await self.get_llm_adapter().get_llm_invocation_params(
            context,
            system_instruction=self._settings.system_instruction,
            convert_developer_to_user=not self.supports_developer_role,
        )
        return ollama_messages(params["messages"])

    async def _process_context(self, context: LLMContext) -> None:
        """One reply: a request, and while the model calls tools (and may), the tools
        run and the request goes again with their results, all in the one reply."""
        self._log_llm_response(context)
        base = await self._request_messages(context)
        model, size, window = self._settings.model, self._settings.context_size, self.window
        server = self.server
        tools = await self._reply_tools(model, server)
        await self.start_ttfb_metrics()
        rounds = self.rounds = []
        try:
            while True:
                messages = [dict(m) for m in base]
                texts = [self.written[r.start : r.end] for r in rounds]
                round_messages(messages, rounds, texts, continued)
                # Once the rounds are used up the model gets no more answers but the
                # one saying so; calls it still makes are not run, and the reply ends.
                last = len(rounds) > MAX_TOOL_ROUNDS
                start = len(self.written)
                done, calls = await self._request(messages, model, server, size, tools)
                if done:
                    self.chat_cached = (
                        done.get("prompt_eval_count") or 0,
                        done.get("eval_count") or 0,
                    )
                    self._tell_counted(done, model, server, size, window)
                    await self._report_usage(done, model, window)
                if not calls or tools is None:
                    return
                round_ = ToolRound(start, len(self.written), calls, [None] * len(calls))
                rounds.append(round_)
                if round_.end > round_.start:
                    await self.push_frame(SpeakNowFrame())
                used_up = len(rounds) > MAX_TOOL_ROUNDS
                if used_up:
                    logger.info(f"{self}: tools called after {MAX_TOOL_ROUNDS} rounds; not run")
                await self._run_round(round_, tools, used_up)
                if last:
                    return
        finally:
            self._settle(rounds)

    async def _request(
        self,
        messages: list[dict],
        model: str,
        server: str | None,
        size: int,
        tools: ToolSet | None,
    ) -> tuple[dict | None, list[dict]]:
        """One request of the reply: its last piece and the tools it called. A
        ``think`` value or tools the server refuses for the model are left out, and
        the request goes again without them (nothing was written then)."""
        think = self.think.value(self._settings.reasoning, model, server)
        while True:
            definitions = tools.definitions if tools is not None else None
            self.tools_sent = definitions
            try:
                return await self._stream_reply(messages, model, server, size, think, definitions)
            except UpstreamError as e:
                if self.think.refused(e, think, model, server):
                    think = None
                elif definitions and tools_refused(e):
                    logger.warning(f"Ollama refused tools for {model} on {server}: {e.detail}")
                    self._no_tools(model, server)
                    tools = None
                else:
                    raise

    async def _reply_tools(self, model: str, server: str | None) -> ToolSet | None:
        """The tools this reply may use: the source's, unless the model cannot take
        them (the page is told so, once a call)."""
        if self.tool_source is None:
            return None
        try:
            tools = await self.tool_source()
        except Exception:
            logger.exception(f"{self}: could not read the tools; this reply has none")
            return None
        if tools is None:
            return None
        key = (server, model)
        if key not in self._uses_tools:
            self._uses_tools[key] = await self.upstreams.uses_tools(model, server)
        if self._uses_tools[key] is False:
            self._no_tools(model, server)
            return None
        return tools

    def _no_tools(self, model: str, server: str | None) -> None:
        key = (server, model)
        self._uses_tools[key] = False
        if key not in self._told_no_tools:
            self._told_no_tools.add(key)
            self.on_tools_left_out(tools_left_out(model))

    async def _run_round(self, round_: ToolRound, tools: ToolSet, used_up: bool) -> None:
        """Run a round's calls one after the other, each result in place as it comes.
        The same call twice in a round runs once; more than ``MAX_CALLS_PER_ROUND``
        calls, a tool that does not exist and calls after the rounds were used up are
        answered without running anything."""
        ran: dict[str, ToolResult] = {}
        for i, call in enumerate(round_.calls):
            name, arguments = call_name(call), call_arguments(call)
            tool = tools.get(name)
            key = json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)
            if used_up:
                result = not_run(ROUNDS_USED)
            elif tool is None:
                result = not_run(f"There is no tool called “{name}”.")
            elif key in ran:
                result = ran[key]
            elif len(ran) >= MAX_CALLS_PER_ROUND:
                result = not_run(TOO_MANY_CALLS)
            else:
                await self._tell_tool({"state": "running", "name": name, "arguments": arguments})
                task = asyncio.create_task(
                    call_tool(tool, arguments, transport=self.upstreams.tool_transport)
                )
                self._orphans.add(task)
                task.add_done_callback(self._orphans.discard)
                self._running = (round_, i, task)
                # Shielded: an interruption stops waiting, not the request.
                result = await asyncio.shield(task)
                self._running = None
                ran[key] = result
            round_.results[i] = result
            await self._tell_tool(
                {"state": "done", **result_meta(call, result), "result": result.text}
            )

    def _settle(self, rounds: list[ToolRound]) -> None:
        """Give every call of the reply a result, also when it was cut off: the
        result that came, else that it was interrupted (the request had gone out) or
        not run."""
        running, self._running = self._running, None
        for round_ in rounds:
            for i, result in enumerate(round_.results):
                if result is not None:
                    continue
                if running and running[0] is round_ and running[1] == i:
                    task = running[2]
                    if task.done() and not task.cancelled() and task.exception() is None:
                        round_.results[i] = task.result()
                    else:
                        round_.results[i] = ToolResult(INTERRUPTED, CUT_OFF)
                        task.add_done_callback(self._orphan_done)
                else:
                    round_.results[i] = not_run("Not run: the reply was cut off first.")

    @staticmethod
    def _orphan_done(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is None:
            result = task.result()
            logger.info(f"A tool call cut off with its reply ended: {result.outcome}")

    async def _tell_tool(self, data: dict) -> None:
        """Tell the page a tool is running or has answered, in order with the reply's
        text (as the reasoning count)."""
        await self.push_frame(RTVIServerMessageFrame(data={"type": "tool", **data}))

    async def _stream_reply(
        self,
        messages: list[dict[str, str]],
        model: str,
        server: str | None,
        size: int,
        think: bool | None,
        tools: list[dict] | None = None,
    ) -> tuple[dict | None, list[dict]]:
        """Stream one answer, pushing its text and the count of its reasoned words;
        the last piece, with the token counts, and the tool calls, as they came."""
        done: dict | None = None
        calls: list[dict] = []
        count = ReasoningCount()
        self._reasoned = False

        def reasoning(text: str) -> None:
            had_words = count.words
            count.add(text)
            # The page is told as soon as the model shows that it reasons.
            if not had_words and count.words:
                self._reasoned = True
                self.think.saw_reasoning(model, server)

        inline = InlineThinking(reasoning)
        stream = self.upstreams.stream_chat(
            model,
            messages,
            server,
            context_size=size,
            keep_alive=self._settings.keep_alive,
            think=think,
            tools=tools,
        )
        try:
            async with aclosing(stream) as pieces:
                async for piece in pieces:
                    # Reasoning counts as the first byte, as on the OpenAI-compatible API.
                    await self.stop_ttfb_metrics()
                    message = piece.get("message") or {}
                    reasoning(message.get("thinking") or "")
                    text = inline.feed(message.get("content") or "")
                    # The count settles when the answer starts: send the last one first.
                    await self._report_reasoning(count.due(now=bool(text)))
                    if text:
                        await self._push_llm_text(text)
                    found = message.get("tool_calls")
                    if isinstance(found, list):
                        calls.extend(c for c in found if isinstance(c, dict))
                    if piece.get("done"):
                        done = piece
            text = inline.flush()
        finally:
            # Also when the reply failed; not when it was interrupted (cancelled),
            # as nothing more of it goes to the page then.
            if not self._interrupted():
                await self._report_reasoning(count.due(now=True))
        if text:
            await self._push_llm_text(text)
        if think is False and inline.unopened:
            self.think.ignored(model, server)
        return done, calls

    @staticmethod
    def _interrupted() -> bool:
        task = asyncio.current_task()
        return task is not None and task.cancelling() > 0

    async def _push_llm_text(self, text: str) -> None:
        self.written += text
        await super()._push_llm_text(text)

    async def _report_reasoning(self, words: int | None) -> None:
        """Send the page the count of words the reply has reasoned, if one is due. It
        goes down the pipeline, so it comes in order with the reply's text."""
        if words is not None:
            data = {"type": "reasoning", "words": words}
            await self.push_frame(RTVIServerMessageFrame(data=data))

    def _tell_counted(
        self, done: dict, model: str, server: str | None, size: int, window: int
    ) -> None:
        """Hand on the counts of a request that ended, unless Ollama left out the
        prompt's: the reply's alone would look like an almost empty context."""
        prompt = done.get("prompt_eval_count")
        if not prompt:
            return
        reply = done.get("eval_count") or 0
        counted = Counted(prompt, reply, self._reasoned, model, server, size, window)
        self.on_counted(counted)

    async def _report_usage(self, done: dict, model: str, window: int) -> None:
        prompt, reply = done.get("prompt_eval_count") or 0, done.get("eval_count") or 0
        await self.start_llm_usage_metrics(
            LLMTokenUsage(
                prompt_tokens=prompt, completion_tokens=reply, total_tokens=prompt + reply
            )
        )
        logger.info(
            f"{self}: reply on {model} ({self.server or self.upstreams.first_server}), "
            f"context {window}: {usage(done)}"
        )
        # The memory budget keeps the prompt below this; more means the estimate of
        # characters per token is off for this model or this conversation.
        if prompt > window - reply_room(window):
            logger.warning(
                f"{self}: the prompt took {prompt} of {window} tokens of context, more "
                "than the memory budget allows for; Ollama drops what does not fit"
            )

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        if not isinstance(exception, UpstreamError):
            return None
        if exception.kind in ("unreachable", "timeout"):
            return ErrorCategory.CONNECTIVITY
        if exception.kind == "status" and exception.status:
            return classify_http_status_code(exception.status)
        return ErrorCategory.SERVER

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        try:
            self.written, self.rounds = "", []
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()
            await self._process_context(frame.context)
        except Exception as e:
            await self.push_error(error_msg=f"Error during completion: {e}", exception=e)
        finally:
            await self.stop_processing_metrics()
            await self.push_frame(LLMFullResponseEndFrame())
