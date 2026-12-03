"""The call's LLM service: Ollama's native streaming chat API (``/api/chat``).

Pipecat's own Ollama service talks to Ollama's OpenAI-compatible endpoint, which
ignores any context size. Ollama keeps one loaded copy of a model with one context
size and reloads it (seconds to minutes) for a request that asks for another, so
every request of a call has to send the session's size: only the native API takes
it (``options.num_ctx``). Each request also says how long Ollama keeps the model
loaded afterwards (``keep_alive``).

The service is a plain Pipecat LLM service: it answers each context frame with the
reply text between ``LLMFullResponseStartFrame`` and ``LLMFullResponseEndFrame``,
takes the model, system instruction, context size and keep-alive time from
update-settings frames,
reports time to first byte, processing time and token usage, and pushes an error
frame when Ollama fails. An interruption cancels the request, which closes the
connection and makes Ollama stop generating.

A model that reasons sends its thinking apart from the answer (``message.thinking``).
It is neither spoken nor kept, as with the OpenAI-compatible endpoint before; it only
ends the time to first byte, which therefore counts until the first reasoning. The
``think`` option is not sent, so each model thinks as Ollama does by default; asking
a model that cannot think not to would be refused.
"""

from __future__ import annotations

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

from voicedm.config import DEFAULT_CONTEXT_SIZE, DEFAULT_KEEP_ALIVE
from voicedm.upstream import UpstreamError, Upstreams, usage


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
    """

    context_size: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    keep_alive: int | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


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
        )
        if settings is not None:
            store.apply_update(settings)
        super().__init__(settings=store, **kwargs)
        self.upstreams = upstreams
        self.server = server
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
        await self.start_ttfb_metrics()
        done: dict | None = None
        stream = self.upstreams.stream_chat(
            model,
            messages,
            self.server,
            context_size=size,
            keep_alive=self._settings.keep_alive,
        )
        async with aclosing(stream) as pieces:
            async for piece in pieces:
                # Reasoning counts as the first byte, as on the OpenAI-compatible API.
                await self.stop_ttfb_metrics()
                text = (piece.get("message") or {}).get("content")
                if text:
                    await self._push_llm_text(text)
                if piece.get("done"):
                    done = piece
        if done:
            await self._report_usage(done, model, window)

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
