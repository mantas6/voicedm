"""What a call keeps of the assistant's replies: the text the model wrote.

Pipecat's assistant aggregator records a reply as the sentences the voice spoke, as
the output transport releases them while their audio plays, joined with single
spaces. The model wrote the reply with its own spacing: a line break between
paragraphs, a quote mark right after a full stop. Ollama reuses its prompt cache only
for the unchanged start of a prompt, and its cache holds the reply as the model wrote
it, so the next request has to carry exactly that text; with the spoken sentences
joined instead, Ollama reads the reply again from the first place where the spacing
differs.

``WrittenReplyAggregator`` therefore keeps in the context the part of the model's text
that the spoken sentences cover (``written_prefix``): all of it for a reply played to
the end, and for an interrupted one its start up to the end of the last sentence
played in full, exactly as written. Should the spoken text not be found in what the
model wrote, the spoken text is kept, as before.

A reply cut off by speech that gave no words goes on (see ``unheard``): the next
request ends with the reply as far as it was spoken, which ends where the sentence that
was cut off began, followed by the whitespace the model wrote after it (``resume``),
and Ollama continues that last message. What the voice then speaks joins the same
message (``continued``), so the reply stays one message, again as the model wrote it.
A model can start the reply over instead of continuing it (some do when they reason
first); then the new text replaces the old.

Once the client has hung up or gone away, the output transport has nowhere to play
the reply, so it lets the rest of it through at once, as if played. None of that was
heard: a reply that ends after the client is gone counts as cut off where the client
left (``connected``).

The text the context holds of each reply when its turn ends (``kept_text``) is stored
with the message, so that the next call on the session starts from the same text and
Ollama's cache holds across calls too (see ``memory.build_context``).

A reply that called tools (see ``tools``) is several messages: for each round, the
model's answer with the words it said before its calls (as far as they were heard)
and the calls as Ollama sent them, then a ``tool`` message with each call's result;
then the words it ended with. They go into the context in that order, exactly as the
requests of the reply sent them, so the next reply's request starts with the same
bytes, and they are what the turn keeps (``kept_parts``) for storage. A call always
has a result there, also when the reply was cut off while the tool ran (see
``OllamaChatLLMService._settle``). In a reply that goes on with a cut-off one, the
first round joins that message, as its words would.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import LLMFullResponseEndFrame, TextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)

from voicedm.random_messages import Drawn
from voicedm.tools import (
    INTERRUPTED,
    ToolRound,
    continues,
    not_run,
    result_meta,
    round_messages,
)
from voicedm.unheard import UnheardUserAggregator

# How much of the start of a cut-off reply a continuation has to repeat to count as
# starting the reply over, in characters other than whitespace.
RESTART_CHARS = 40


def without_space(text: str) -> str:
    return "".join(text.split())


def restarted(before: str, continuation: str) -> bool:
    """Whether ``continuation`` starts ``before`` over instead of going on from it."""
    start = without_space(before)[:RESTART_CHARS]
    return bool(start) and without_space(continuation).startswith(start)


def continued(before: str, continuation: str) -> str:
    """A cut-off reply with what came after it: joined, or the continuation alone if
    it started the reply over."""
    return continuation if restarted(before, continuation) else before + continuation


def resume_point(text: str) -> str:
    """``text``, a reply as far as it was spoken, up to where the sentence that was cut
    off begins. Pipecat's sentence splitting gives the voice an opening quote mark (or
    other marks without letters) at the end of the sentence before; those are left out,
    with the whitespace in front of them kept."""
    stripped = text.rstrip()
    start = len(stripped)
    while start > 0 and not stripped[start - 1].isspace():
        start -= 1
    tail = stripped[start:]
    if start > 0 and not any(char.isalnum() for char in tail):
        return stripped[:start]
    return text


def written_prefix(written: str, spoken: str) -> str | None:
    """The start of ``written`` (the model's text) that holds ``spoken`` (the spoken
    sentences, joined), compared without whitespace; it ends with the last character
    of ``spoken``. None if ``written`` does not start with the words of ``spoken``."""
    end = i = 0
    for char in spoken:
        if char.isspace():
            continue
        while i < len(written) and written[i].isspace():
            i += 1
        if i == len(written) or written[i] != char:
            return None
        i += 1
        end = i
    return written[:end]


@dataclass
class KeptPart:
    """A message a reply that called tools put into the context (``message``, the
    context's own), for storage: with ``meta`` for a tool's result
    (``tools.result_meta``), ``joined`` for a first round that joined the cut-off
    reply it went on with, and ``cut`` for words cut off before their end."""

    message: dict[str, Any]
    meta: dict[str, Any] | None = None
    joined: bool = False
    cut: bool = False


def heard_texts(written: str, heard: int, rounds: list[ToolRound]) -> list[str]:
    """Each round's words, as far as the first ``heard`` characters of the reply's
    ``written`` text go: all of them when only whitespace of them was not heard."""
    texts = []
    for r in rounds:
        if heard >= r.end or not written[heard : r.end].strip():
            texts.append(written[r.start : r.end])
        else:
            texts.append(written[r.start : max(r.start, heard)])
    return texts


class WrittenReplyAggregator(LLMAssistantAggregator):
    """The assistant aggregator, keeping a reply in the context as the model wrote it
    (``written`` gives the text the LLM service has produced for the current reply).

    A reply that follows another assistant message, rather than a user message,
    continues it: its text joins that message instead of becoming one of its own.

    ``connected`` says whether the client is still there to hear the reply; text
    released after it has gone is not kept, and the reply counts as interrupted.

    ``kept_text`` is the text of the last reply kept, as the context held it then: the
    whole message, also when the reply went on from an earlier one.

    ``rounds`` gives the rounds of tool calls of the current reply (the LLM
    service's ``rounds``, a new list for each reply); a reply with any is kept as
    several messages, which ``kept_parts`` lists for its turn (None for a reply
    without).
    """

    def __init__(
        self,
        context: LLMContext,
        *,
        written: Callable[[], str],
        connected: Callable[[], bool] = lambda: True,
        rounds: Callable[[], list[ToolRound]] = lambda: [],
        **kwargs,
    ) -> None:
        super().__init__(context, **kwargs)
        self._written = written
        self._connected = connected
        self._rounds = rounds
        # The last reply kept, and the whitespace the model wrote after it.
        self._kept: dict | None = None
        self._space = ""
        self.kept_text = ""
        self.kept_parts: list[KeptPart] | None = None
        # The rounds already in the context (by identity): a reply's go in once.
        self._kept_rounds: list[ToolRound] | None = None
        self._stopping_interrupted = False

    async def _handle_llm_end(self, frame: LLMFullResponseEndFrame) -> None:
        # The reply has been played to its end.
        user = self._paired_user_aggregator
        if isinstance(user, UnheardUserAggregator):
            user.reply_ended()
        if self._connected():
            await super()._handle_llm_end(frame)
        else:
            await self._trigger_assistant_turn_stopped(interrupted=True)

    async def _handle_text(self, frame: TextFrame) -> None:
        if self._connected():
            await super()._handle_text(frame)

    def aggregation_string(self) -> str:
        spoken = super().aggregation_string()
        if not spoken.strip():
            return spoken
        return written_prefix(self._written(), spoken) or spoken

    def _new_rounds(self) -> list[ToolRound]:
        rounds = self._rounds()
        return [] if rounds is self._kept_rounds else rounds

    async def _trigger_assistant_turn_stopped(self, *, interrupted: bool = False) -> None:
        # A reply cut off before its start reached here may have called tools all
        # the same: their calls and results must not be lost.
        if not self._assistant_turn_start_timestamp and self._new_rounds():
            await self._trigger_assistant_turn_started()
        self._stopping_interrupted = interrupted
        self.kept_parts = None
        await super()._trigger_assistant_turn_stopped(interrupted=interrupted)

    async def _add_aggregation_to_context(self) -> str:
        rounds = self._new_rounds()
        if rounds:
            return await self._add_rounds_to_context(rounds)
        if not self._aggregation:
            return ""
        messages = self._context.messages
        last = messages[-1] if messages else None
        if last is None or not continues(messages):
            aggregation = await super()._add_aggregation_to_context()
            if aggregation:
                self._note_kept(self._context.messages[-1], aggregation)
            return aggregation
        aggregation = self.aggregation_string()
        await self.reset()
        last["content"] = continued(last["content"], aggregation)
        self._note_kept(last, aggregation)
        return aggregation

    async def _add_rounds_to_context(self, rounds: list[ToolRound]) -> str:
        """Put a reply that called tools into the context (see the module): its
        rounds with the words heard of each, the results, and the words heard after
        the last round. Returns what was heard of it, as the spoken text."""
        self._kept_rounds = self._rounds()
        written = self._written()
        spoken = super().aggregation_string() if self._aggregation else ""
        await self.reset()
        heard = written_prefix(written, spoken) if spoken.strip() else ""
        if heard is None:  # the spoken text is not the model's: keep what it wrote
            heard = written[: rounds[-1].end] if self._stopping_interrupted else written
        texts = heard_texts(written, len(heard), rounds)
        messages = self._context.messages
        joins = continues(messages)
        added = iter(round_messages(messages, rounds, texts, continued))
        parts: list[KeptPart] = []
        for r, text in zip(rounds, texts, strict=True):
            cut = len(text) < r.end - r.start
            parts.append(KeptPart(next(added), joined=joins and not parts, cut=cut))
            for call, result in zip(r.calls, r.results, strict=True):
                meta = result_meta(call, result or not_run(INTERRUPTED))
                parts.append(KeptPart(next(added), meta=meta))
        final = written[rounds[-1].end : len(heard)] if len(heard) > rounds[-1].end else ""
        if final.strip():
            message = {"role": "assistant", "content": final}
            messages.append(message)
            parts.append(KeptPart(message, cut=self._stopping_interrupted))
            self._note_kept(message, heard)
        else:
            self._kept = None
        self.kept_parts = parts
        return heard

    def _note_kept(self, message: dict, aggregation: str) -> None:
        written = self._written()
        rest = written[len(aggregation) :] if written.startswith(aggregation) else ""
        self._kept = message
        self._space = rest[: len(rest) - len(rest.lstrip())]
        self.kept_text = message["content"]

    def resume(self) -> None:
        """Ready the context for the cut-off reply to go on, if it ends with that reply:
        from its ``resume_point``, followed by the whitespace the model wrote there (a
        space if none is known), so that the continuation does not run on from its
        last word."""
        messages = self._context.messages
        last = messages[-1] if messages else None
        if last is None or last is not self._kept:
            return
        content = resume_point(last["content"])
        if content and not content[-1].isspace():
            content += self._space or " "
        last["content"] = content


class ContextAggregators(LLMContextAggregatorPair):
    """A pair of context aggregators made elsewhere."""

    def __init__(self, user: LLMUserAggregator, assistant: LLMAssistantAggregator) -> None:
        self._user = user
        self._assistant = assistant


def context_aggregators(
    context: LLMContext,
    *,
    written: Callable[[], str],
    connected: Callable[[], bool] = lambda: True,
    rounds: Callable[[], list[ToolRound]] = lambda: [],
    user_params: LLMUserAggregatorParams | None = None,
    on_unheard: Callable[[bool], Awaitable[None]] | None = None,
    draw: Callable[[str], Awaitable[Drawn | None]] | None = None,
    on_drawn: Callable[[Drawn], None] | None = None,
) -> LLMContextAggregatorPair:
    """Pipecat's pair of context aggregators, with ``UnheardUserAggregator`` as the
    user one and ``WrittenReplyAggregator`` as the assistant one."""
    assistant = WrittenReplyAggregator(context, written=written, connected=connected, rounds=rounds)
    user = UnheardUserAggregator(
        context,
        params=user_params or LLMUserAggregatorParams(),
        resume=assistant.resume,
        on_unheard=on_unheard,
        draw=draw,
        on_drawn=on_drawn,
    )
    # Pipecat wires this when it makes the pair.
    assistant._paired_user_aggregator = user
    return ContextAggregators(user, assistant)
