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
first, or always reason); then the new text replaces the old. It may start over word
for word or in other words; both are caught (``restarted``). A model may also go on
without the space between the two parts, or with one more: ``continued`` joins them
with one.

Once the client has hung up or gone away, the output transport has nowhere to play
the reply, so it lets the rest of it through at once, as if played. None of that was
heard: a reply that ends after the client is gone counts as cut off where the client
left (``connected``).
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

from pipecat.frames.frames import LLMFullResponseEndFrame, TextFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregator,
    LLMUserAggregatorParams,
)

from voicedm.unheard import UnheardUserAggregator

# How much of the start of a cut-off reply a continuation has to repeat to count as
# starting the reply over, in characters other than whitespace.
RESTART_CHARS = 40
# A continuation that starts with the reply's first word and, within its first
# RETOLD_WITHIN words, repeats RETOLD_RUN words in a row of the reply's first sentence,
# or RETOLD_SHORT_RUNS different runs of RETOLD_SHORT_RUN words of it, tells the reply
# over in other words.
RETOLD_RUN = 5
RETOLD_SHORT_RUN = 3
RETOLD_SHORT_RUNS = 2
RETOLD_WITHIN = 30
# Marks that go right after the word before them, with no space.
ATTACHED = ",.;:!?)]}…”’%'"

_WORD = re.compile(r"[^\W_]+")
_SENTENCE_END = re.compile(r"[.!?…]+(?=[\s\"”’')\]*]|$)")


def without_space(text: str) -> str:
    return "".join(text.split())


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def retold(before: str, continuation: str) -> bool:
    """Whether ``continuation`` tells ``before`` over in other words: it starts with
    the same word, written with a capital as at the start of a reply, and soon
    repeats a run of words of the reply's first sentence ("Once upon a time there was
    a small grey cat named Miso." told over as "Once to the left of the bakery, a
    small grey cat named Miso ..."), or two shorter runs of it ("In a quiet old
    library, there lived an owl named Hoot." told over as "In a quiet, ancient
    library, an owl named Orion ..."). A reply that goes on mentions such things
    again too, but rarely five words in a row of its own opening after its first
    word, or two runs of three of them after starting with the same word."""
    first, again = _words(before), _words(continuation)
    if not first or not again or again[0] != first[0] or not again[0][0].isupper():
        return False
    end = _SENTENCE_END.search(before)
    opening = [w.lower() for w in _words(before[: end.end()] if end else before)]
    told = [w.lower() for w in again[:RETOLD_WITHIN]]

    def runs(words: list[str], size: int, start: int = 0) -> set[tuple[str, ...]]:
        return {tuple(words[i : i + size]) for i in range(start, len(words) - size + 1)}

    if runs(opening, RETOLD_RUN, 1) & runs(told, RETOLD_RUN, 1):
        return True
    return len(runs(opening, RETOLD_SHORT_RUN) & runs(told, RETOLD_SHORT_RUN)) >= RETOLD_SHORT_RUNS


def restarted(before: str, continuation: str) -> bool:
    """Whether ``continuation`` starts ``before`` over instead of going on from it:
    word for word, or in other words (``retold``)."""
    start = without_space(before)[:RESTART_CHARS]
    if not start:
        return False
    return without_space(continuation).startswith(start) or retold(before, continuation)


def joined(before: str, continuation: str) -> str:
    """``before`` and ``continuation`` with the whitespace between them as one of the
    two wrote it, or a space if neither did and the continuation does not start with
    a mark that goes right after a word (a comma, a full stop)."""
    if not before or not continuation:
        return before + continuation
    head, tail = before.rstrip(), continuation.lstrip()
    gap, other = before[len(head) :], continuation[: len(continuation) - len(tail)]
    if not gap and not other and tail[0] not in ATTACHED:
        gap = " "
    # Two gaps: one, the one with a line break if only one has.
    elif not gap or ("\n" in other and "\n" not in gap):
        gap = other
    return head + gap + tail


def continued(before: str, continuation: str) -> str:
    """A cut-off reply with what came after it: joined, or the continuation alone if
    it started the reply over."""
    if restarted(before, continuation):
        return continuation
    return joined(before, continuation)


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


class WrittenReplyAggregator(LLMAssistantAggregator):
    """The assistant aggregator, keeping a reply in the context as the model wrote it
    (``written`` gives the text the LLM service has produced for the current reply).

    A reply that follows another assistant message, rather than a user message,
    continues it: its text joins that message instead of becoming one of its own.

    ``connected`` says whether the client is still there to hear the reply; text
    released after it has gone is not kept, and the reply counts as interrupted.
    """

    def __init__(
        self,
        context: LLMContext,
        *,
        written: Callable[[], str],
        connected: Callable[[], bool] = lambda: True,
        **kwargs,
    ) -> None:
        super().__init__(context, **kwargs)
        self._written = written
        self._connected = connected
        # The last reply kept, and the whitespace the model wrote after it.
        self._kept: dict | None = None
        self._space = ""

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

    async def _add_aggregation_to_context(self) -> str:
        if not self._aggregation:
            return ""
        messages = self._context.messages
        last = messages[-1] if messages else None
        if (
            last is None
            or last.get("role") != "assistant"
            or not isinstance(last.get("content"), str)
        ):
            aggregation = await super()._add_aggregation_to_context()
            if aggregation:
                self._note_kept(self._context.messages[-1], aggregation)
            return aggregation
        aggregation = self.aggregation_string()
        await self.reset()
        last["content"] = continued(last["content"], aggregation)
        self._note_kept(last, aggregation)
        return aggregation

    def _note_kept(self, message: dict, aggregation: str) -> None:
        written = self._written()
        rest = written[len(aggregation) :] if written.startswith(aggregation) else ""
        self._kept = message
        self._space = rest[: len(rest) - len(rest.lstrip())]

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
    user_params: LLMUserAggregatorParams | None = None,
    on_unheard: Callable[[bool], Awaitable[None]] | None = None,
) -> LLMContextAggregatorPair:
    """Pipecat's pair of context aggregators, with ``UnheardUserAggregator`` as the
    user one and ``WrittenReplyAggregator`` as the assistant one."""
    assistant = WrittenReplyAggregator(context, written=written, connected=connected)
    user = UnheardUserAggregator(
        context,
        params=user_params or LLMUserAggregatorParams(),
        resume=assistant.resume,
        on_unheard=on_unheard,
    )
    # Pipecat wires this when it makes the pair.
    assistant._paired_user_aggregator = user
    return ContextAggregators(user, assistant)
