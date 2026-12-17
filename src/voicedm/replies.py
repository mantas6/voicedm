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
"""

from __future__ import annotations

from collections.abc import Callable

from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregator,
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)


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
    (``written`` gives the text the LLM service has produced for the current reply)."""

    def __init__(self, context: LLMContext, *, written: Callable[[], str], **kwargs) -> None:
        super().__init__(context, **kwargs)
        self._written = written

    def aggregation_string(self) -> str:
        spoken = super().aggregation_string()
        if not spoken.strip():
            return spoken
        return written_prefix(self._written(), spoken) or spoken


def context_aggregators(
    context: LLMContext,
    *,
    written: Callable[[], str],
    user_params: LLMUserAggregatorParams | None = None,
) -> LLMContextAggregatorPair:
    """Pipecat's pair of context aggregators, with ``WrittenReplyAggregator`` as the
    assistant one."""
    pair = LLMContextAggregatorPair(context, user_params=user_params)
    pair._assistant = WrittenReplyAggregator(
        context, written=written, _paired_user_aggregator=pair.user()
    )
    return pair
