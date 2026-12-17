"""The call's LLM service: replies streamed from the session's LLM server.

The requests go through ``Upstreams.stream_chat`` to the backend of the call's
server (for Ollama, its native ``/api/chat``; see ``upstream.py``), which gives every
reply in the same pieces (``ChatPiece``). Pipecat's own Ollama service talks to
Ollama's OpenAI-compatible endpoint, which ignores any context size. Ollama keeps one
loaded copy of a model with one context size and reloads it (seconds to minutes) for
a request that asks for another, so every request of a call has to send the
session's size: only the native API takes it (``options.num_ctx``). Each request also
says how long Ollama keeps the model loaded afterwards (``keep_alive``).

The service is a plain Pipecat LLM service: it answers each context frame with the
reply text between ``LLMFullResponseStartFrame`` and ``LLMFullResponseEndFrame``,
takes the model, system instruction, context size, keep-alive time and reasoning
setting from update-settings frames,
reports time to first byte, processing time and token usage, and pushes an error
frame when the server fails. An interruption cancels the request, which closes the
connection and makes the server stop generating.

The session's reasoning setting decides what the request asks of the model's
reasoning: for Ollama its ``think`` option, not sent (the model reasons or not as it
does by default), true or false (see ``think_option``); for OpenRouter its
``reasoning``, which also takes an effort level (see ``openrouter.reasoning_field``).
Each backend makes its value from the setting (``LLMBackend.think_option``).
A model that reasons sends its thinking apart from the answer (``ChatPiece.reasoning``,
from Ollama's ``message.thinking``). It is neither spoken nor kept, as with the
OpenAI-compatible endpoint before; it only ends the time to first byte, which
therefore counts until the first reasoning.
Reasoning a model writes into the answer text itself, between reasoning markers
(``<think>`` tags, or a model's own) or before a lone closing one, is taken out as
well (``InlineThinking``). The words of both are counted, and the page is sent the
count as it grows (``ReasoningCount``), never the reasoning itself.

A setting must never make a call fail: a value a server refuses for a model is sent
once more without it and then left out for that model (``ThinkOption``).

A reply that goes on after speech without words (see ``unheard``) ends its request
with the reply so far as an assistant message. A server that refuses that (an
OpenRouter model without "prefill") leaves the reply as it was: the refusal is
logged, and the page is told nothing.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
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

from voicedm.config import (
    DEFAULT_CONTEXT_SIZE,
    DEFAULT_FAST_PROVIDER,
    DEFAULT_KEEP_ALIVE,
    DEFAULT_REASONING,
    OPENROUTER_SERVER,
    REASONING_LABELS,
)
from voicedm.openrouter import CHEAPEST
from voicedm.upstream import (
    ChatPiece,
    Think,
    UpstreamError,
    Upstreams,
    Usage,
    think_option,
    think_refused,
)


def reply_room(window: int) -> int:
    """Tokens of a context window kept free for the reply (and a model's reasoning),
    so a prompt never has to fill the window."""
    return window // 4


@dataclass
class ChatSettings(LLMSettings):
    """Settings of ``ChatLLMService``.

    Parameters:
        context_size: Tokens of context Ollama loads the model with (``num_ctx``).
        keep_alive: Seconds Ollama keeps the model loaded after a request, -1 for
            no limit (``keep_alive``).
        reasoning: Whether the model is asked to reason: "default", "on", "off" or an
            effort level (see ``LLMBackend.think_option``).
        fast_provider: Whether a server that picks among providers (OpenRouter) is
            asked for the one that answers first.
    """

    context_size: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keep_alive: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    reasoning: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    fast_provider: bool | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


# (server, model, think value) -> why it is left out, as the page is told ("": it is
# not told)
Dropped = dict[tuple[str | None, str, Think], str]
# (reasoning setting, server, side=...) -> the think value a server gets for it
ThinkMaker = Callable[..., Think]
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


def ollama_think(reasoning: str, server: str | None, *, side: bool = False) -> Think:
    return think_option(reasoning, side=side)


def left_out(value: Think, model: str) -> str:
    """The notice for a model whose server refused a level (or anything but on and
    off, which have their own)."""
    label = REASONING_LABELS.get(str(value), str(value))
    return (
        f"The server does not take Reasoning “{label}” for the model “{model}”, so the "
        "setting is left out and the model does what it does by default."
    )


class ThinkOption:
    """What a call sends for a model's reasoning (Ollama's ``think`` option,
    OpenRouter's ``reasoning``), given the session's reasoning setting, less what did
    not work for that model. ``option`` makes the value from the setting for a
    server (``Upstreams.think_option``); without it, Ollama's is used.

    A value a server refuses for a model (``think: true`` for one Ollama does not
    list as able to reason; a level or off an OpenRouter model does not take) is not
    sent to that model on that server again, so no reply needs two requests; the
    refused request goes once more without it. The least reasoning a summary asks
    of an OpenRouter model is left out the same way, without telling the page. Such a model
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
        option: ThinkMaker | None = None,
    ) -> None:
        self.notify = notify or (lambda message: None)
        self._dropped: Dropped = {} if dropped is None else dropped
        self.reasoned: Reasoned = set() if reasoned is None else reasoned
        self.option = option
        # (server, model, think value) -> the message this call was told of it
        self._told: dict[tuple[str | None, str, Think], str] = {}

    def value(self, reasoning: str, model: str, server: str | None, *, side: bool = False) -> Think:
        """The think value to send to ``model`` on ``server`` (None: none)."""
        value = (self.option or ollama_think)(reasoning, server, side=side)
        key = (server, model, value)
        if value is None or key not in self._dropped:
            return value
        self._tell(key)
        return None

    def refused(self, error: Exception, value: Think, model: str, server: str | None) -> bool:
        """Whether ``error`` is the server refusing the ``value`` sent; if so, it is not
        sent to the model again and the request is to be made once more without it."""
        if value is None or not isinstance(error, UpstreamError) or not think_refused(error):
            return False
        name = "OpenRouter" if server == OPENROUTER_SERVER else "Ollama"
        logger.warning(f"{name} refused think={value} for {model} on {server}: {error.detail}")
        if value == CHEAPEST:
            message = ""  # only summaries asked for it: nothing the page needs to know
        elif isinstance(value, str):
            message = left_out(value, model)
        elif not value:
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

    def _drop(self, key: tuple[str | None, str, Think], message: str) -> None:
        self._dropped.setdefault(key, message)
        self._tell(key)

    def _tell(self, key: tuple[str | None, str, Think]) -> None:
        message = self._dropped[key]
        if message and self._told.get(key) != message:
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


def refused_request(error: UpstreamError) -> bool:
    """Whether a server refused a request as it was put (HTTP 400 or 422, before the
    stream or as its first piece), rather than failing to answer it."""
    return error.kind in ("status", "error") and error.status in (400, 422)


def chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Chat messages as the backends take them: a role and text content."""
    result = []
    for message in messages:
        content = message.get("content") or ""
        if not isinstance(content, str):  # OpenAI-style parts: keep the text ones
            content = "".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            )
        result.append({"role": message["role"], "content": content})
    return result


class ChatLLMService(LLMService):
    """Streams replies from one of the configured LLM servers (``server``, a name
    from ``Upstreams``).

    The context size the model was really loaded with can be smaller than asked for;
    ``note_loaded_context`` records it, and ``window`` is what the current model and
    size really get. ``on_context_changed`` is called when a settings change gives
    the next request another context size, system instruction or model (whose
    context can be smaller).
    """

    Settings = ChatSettings
    _settings: ChatSettings

    # Ollama ignores messages in the "developer" role; they are sent as the user's.
    supports_developer_role = False

    def __init__(
        self,
        *,
        upstreams: Upstreams,
        server: str | None = None,
        settings: ChatSettings | None = None,
        think: ThinkOption | None = None,
        **kwargs,
    ) -> None:
        store = ChatSettings(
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
            fast_provider=DEFAULT_FAST_PROVIDER,
        )
        if settings is not None:
            store.apply_update(settings)
        super().__init__(settings=store, **kwargs)
        self.upstreams = upstreams
        self.server = server
        self.think = think or ThinkOption()
        if self.think.option is None:
            self.think.option = upstreams.think_option
        # (model, context size asked for) -> context size Ollama loaded it with
        self._loaded: dict[tuple[str, int], int] = {}
        # The text of the current (or last) reply as the model wrote it, without its
        # reasoning: what the context keeps of the reply (see ``replies``).
        self.written = ""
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
        if changed.keys() & {"context_size", "system_instruction", "model"}:
            await self._call_event_handler("on_context_changed")
        return changed

    async def _request_messages(self, context: LLMContext) -> list[dict[str, str]]:
        params = await self.get_llm_adapter().get_llm_invocation_params(
            context,
            system_instruction=self._settings.system_instruction,
            convert_developer_to_user=not self.supports_developer_role,
        )
        return chat_messages(params["messages"])

    async def _process_context(self, context: LLMContext) -> None:
        self._log_llm_response(context)
        messages = await self._request_messages(context)
        model, size, window = self._settings.model, self._settings.context_size, self.window
        server = self.server
        think = self.think.value(self._settings.reasoning, model, server)
        # A reply going on after speech without words (see ``unheard``).
        continuing = bool(messages) and messages[-1]["role"] == "assistant"
        await self.start_ttfb_metrics()
        try:
            try:
                done = await self._stream_reply(messages, model, server, size, think)
            except UpstreamError as e:
                # Refused before anything was written: once more without the option.
                if self.written or not self.think.refused(e, think, model, server):
                    raise
                done = await self._stream_reply(messages, model, server, size, None)
        except UpstreamError as e:
            if not (continuing and not self.written and refused_request(e)):
                raise
            logger.warning(
                f"{self}: {server} refused to go on with a cut-off reply on {model}; it "
                f"stays as it was: {e.detail or e}"
            )
            return
        if done and done.usage:
            await self._report_usage(done.usage, model, window)

    async def _stream_reply(
        self,
        messages: list[dict[str, str]],
        model: str,
        server: str | None,
        size: int,
        think: Think,
    ) -> ChatPiece | None:
        """Stream one reply, pushing its text and the count of its reasoned words;
        the last piece, with the token counts."""
        done: ChatPiece | None = None
        count = ReasoningCount()

        def reasoning(text: str) -> None:
            had_words = count.words
            count.add(text)
            # The page is told as soon as the model shows that it reasons.
            if not had_words and count.words:
                self.think.saw_reasoning(model, server)

        inline = InlineThinking(reasoning)
        stream = self.upstreams.stream_chat(
            model,
            messages,
            server,
            context_size=size,
            keep_alive=self._settings.keep_alive,
            think=think,
            fast_provider=bool(self._settings.fast_provider),
        )
        try:
            async with aclosing(stream) as pieces:
                async for piece in pieces:
                    # Reasoning counts as the first byte, as on the OpenAI-compatible API.
                    await self.stop_ttfb_metrics()
                    reasoning(piece.reasoning)
                    text = inline.feed(piece.text)
                    # The count settles when the answer starts: send the last one first.
                    await self._report_reasoning(count.due(now=bool(text)))
                    if text:
                        await self._push_llm_text(text)
                    if piece.done:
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
        return done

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

    async def _report_usage(self, usage: Usage, model: str, window: int) -> None:
        prompt, reply = usage.prompt_tokens, usage.reply_tokens
        await self.start_llm_usage_metrics(
            LLMTokenUsage(
                prompt_tokens=prompt, completion_tokens=reply, total_tokens=prompt + reply
            )
        )
        logger.info(
            f"{self}: reply on {model} ({self.server or self.upstreams.first_server}), "
            f"context {window}: {usage.detail}"
        )
        # What the reply cost, for the page, where the server says (OpenRouter). Down
        # the pipeline, so it comes after the reply's text.
        if usage.cost is not None:
            data = {
                "type": "usage",
                "cost": usage.cost,
                "prompt_tokens": prompt,
                "reply_tokens": reply,
                "reasoning_tokens": usage.reasoning_tokens,
            }
            await self.push_frame(RTVIServerMessageFrame(data=data))
        # The memory budget keeps the prompt below this; more means the estimate of
        # characters per token is off for this model or this conversation.
        if prompt > window - reply_room(window):
            logger.warning(
                f"{self}: the prompt took {prompt} of {window} tokens of context, more "
                "than the memory budget allows for; the server drops what does not fit"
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
            self.written = ""
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()
            await self._process_context(frame.context)
        except Exception as e:
            await self.push_error(error_msg=f"Error during completion: {e}", exception=e)
        finally:
            await self.stop_processing_metrics()
            await self.push_frame(LLMFullResponseEndFrame())
