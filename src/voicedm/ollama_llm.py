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
Reasoning a model writes into the answer text itself, between ``<think>`` tags or
before a lone ``</think>``, is taken out as well (``InlineThinking``).

A setting must never make a call fail: a ``think`` value Ollama refuses for a model
is sent once more without it and then left out for that model (``ThinkOption``).
"""

from __future__ import annotations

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
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.utils.errors import ErrorCategory, classify_http_status_code
from pipecat.utils.types import NOT_GIVEN, NotGiven

from voicedm.config import DEFAULT_CONTEXT_SIZE, DEFAULT_KEEP_ALIVE, DEFAULT_REASONING
from voicedm.upstream import UpstreamError, Upstreams, think_option, think_refused, usage


def reply_room(window: int) -> int:
    """Tokens of a context window kept free for the reply (and a model's reasoning),
    so a prompt never has to fill the window."""
    return window // 4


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


class ThinkOption:
    """What a call sends as Ollama's ``think`` option for a model, given the
    session's reasoning setting, less what did not work for that model.

    A value Ollama refuses for a model (``think: true`` for one that cannot reason)
    is not sent to that model on that server again, so no reply needs two requests;
    the refused request goes once more without it. So is ``think: false`` for a
    model that reasoned in its answer text anyway: without the option, Ollama keeps
    its reasoning apart, where it is not spoken.

    The spoken replies and the side requests of a call share one, so they learn from
    each other. What was learnt is kept in ``dropped``, which the bot shares between
    the calls of a server run: a model that reasons when asked not to would
    otherwise speak its reasoning in the first reply of every call. ``notify`` gets
    a message for the page once per call for each value left out.
    """

    def __init__(
        self, notify: Callable[[str], None] | None = None, dropped: Dropped | None = None
    ) -> None:
        self.notify = notify or (lambda message: None)
        self._dropped: Dropped = {} if dropped is None else dropped
        self._told: set[tuple[str | None, str, bool]] = set()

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
        if value:
            message = f"The model “{model}” cannot reason, so the Reasoning setting is left out."
        else:
            message = (
                f"The model “{model}” cannot be asked not to reason, so the Reasoning "
                "setting is left out."
            )
        self._drop((server, model, value), message)
        return True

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
        if key not in self._told:
            self._told.add(key)
            self.notify(self._dropped[key])


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def _tag_start(text: str) -> int:
    """How many characters at the end of ``text`` may begin a reasoning tag."""
    for count in range(min(len(text), len(THINK_CLOSE) - 1), 0, -1):
        tail = text[-count:]
        if THINK_OPEN.startswith(tail) or THINK_CLOSE.startswith(tail):
            return count
    return 0


class InlineThinking:
    """Takes reasoning out of a reply's text as it streams in.

    Ollama keeps a model's reasoning apart from its text when it understands the
    model's way of reasoning. What it leaves in the text is dropped here: anything
    between ``<think>`` and ``</think>``, and a ``</think>`` that was never opened,
    with the text before it in the same piece. A model asked not to reason writes
    such a lone tag when its template closes an empty reasoning block and it reasons
    on regardless; what came before the tag in earlier pieces has gone on already,
    and ``unopened`` says that this happened. Text that may be the start of a tag is
    held back until the next piece shows whether it is one.
    """

    def __init__(self) -> None:
        self._held = ""
        self._inside = False
        self.unopened = False

    def feed(self, text: str) -> str:
        """The part of ``text`` (the next piece) that is answer."""
        text, self._held = self._held + text, ""
        kept: list[str] = []
        while text:
            start, end = text.find(THINK_OPEN), text.find(THINK_CLOSE)
            if self._inside:
                if end < 0:
                    self._held = text[len(text) - _tag_start(text) :]
                    break
                text, self._inside = text[end + len(THINK_CLOSE) :], False
            elif end >= 0 and (start < 0 or end < start):
                text, self.unopened = text[end + len(THINK_CLOSE) :], True
            elif start >= 0:
                kept.append(text[:start])
                text, self._inside = text[start + len(THINK_OPEN) :], True
            else:
                cut = len(text) - _tag_start(text)
                kept.append(text[:cut])
                self._held = text[cut:]
                break
        return "".join(kept)

    def flush(self) -> str:
        """What was held back at the end of the reply: text that was no tag after
        all. Reasoning that was never closed is dropped."""
        held, self._held = self._held, ""
        return "" if self._inside else held


def ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Chat messages as Ollama's native API takes them: a role and text content."""
    result = []
    for message in messages:
        content = message.get("content") or ""
        if not isinstance(content, str):  # OpenAI-style parts: keep the text ones
            content = "".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            )
        result.append({"role": message["role"], "content": content})
    return result


class OllamaChatLLMService(LLMService):
    """Streams replies from Ollama's native ``/api/chat`` on one of the configured
    Ollama servers (``server``, a name from ``Upstreams``).

    The context size the model was really loaded with can be smaller than asked for;
    ``note_loaded_context`` records it, and ``window`` is what the current model and
    size really get. ``on_context_changed`` is called when a settings change gives
    the next request another context size, system instruction or model (whose
    context can be smaller).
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
        return ollama_messages(params["messages"])

    async def _process_context(self, context: LLMContext) -> None:
        self._log_llm_response(context)
        messages = await self._request_messages(context)
        model, size, window = self._settings.model, self._settings.context_size, self.window
        server = self.server
        think = self.think.value(self._settings.reasoning, model, server)
        await self.start_ttfb_metrics()
        try:
            done = await self._stream_reply(messages, model, server, size, think)
        except UpstreamError as e:
            # Refused before anything was written: once more without the option.
            if not self.think.refused(e, think, model, server):
                raise
            done = await self._stream_reply(messages, model, server, size, None)
        if done:
            await self._report_usage(done, model, window)

    async def _stream_reply(
        self,
        messages: list[dict[str, str]],
        model: str,
        server: str | None,
        size: int,
        think: bool | None,
    ) -> dict | None:
        """Stream one reply, pushing its text; the last piece, with the token counts."""
        done: dict | None = None
        inline = InlineThinking()
        stream = self.upstreams.stream_chat(
            model,
            messages,
            server,
            context_size=size,
            keep_alive=self._settings.keep_alive,
            think=think,
        )
        async with aclosing(stream) as pieces:
            async for piece in pieces:
                # Reasoning counts as the first byte, as on the OpenAI-compatible API.
                await self.stop_ttfb_metrics()
                text = inline.feed((piece.get("message") or {}).get("content") or "")
                if text:
                    await self._push_llm_text(text)
                if piece.get("done"):
                    done = piece
        text = inline.flush()
        if text:
            await self._push_llm_text(text)
        if think is False and inline.unopened:
            self.think.ignored(model, server)
        return done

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
            await self.push_frame(LLMFullResponseStartFrame())
            await self.start_processing_metrics()
            await self._process_context(frame.context)
        except Exception as e:
            await self.push_error(error_msg=f"Error during completion: {e}", exception=e)
        finally:
            await self.stop_processing_metrics()
            await self.push_frame(LLMFullResponseEndFrame())
