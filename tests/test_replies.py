"""What the context keeps of a reply: the model's own text for what was spoken."""

import pytest
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.utils.string import TextPartForConcatenation

from voicedm.replies import WrittenReplyAggregator, written_prefix


@pytest.mark.parametrize(
    ("written", "spoken", "kept"),
    [
        # Played to the end: all of it, with the model's spacing.
        ("Hello.\n\nHow are you?", "Hello. How are you?", "Hello.\n\nHow are you?"),
        # Interrupted: up to the end of the last sentence played, nothing after it.
        ("One.\n\nTwo.  Three", "One. Two.", "One.\n\nTwo."),
        ('He said. "Go!" Then', 'He said. "', 'He said. "'),
        ("*Sighs.* Fine.", "*Sighs.*", "*Sighs.*"),
        # Text the spoken sentences do not come from.
        ("Hello there.", "Goodbye.", None),
        ("Hi.", "Hi. And more.", None),
    ],
)
def test_written_prefix(written, spoken, kept):
    assert written_prefix(written, spoken) == kept


def spoken(aggregator: WrittenReplyAggregator, *sentences: str) -> None:
    """The output transport has released these sentences, their audio played."""
    aggregator._aggregation = [
        TextPartForConcatenation(text, includes_inter_part_spaces=True) for text in sentences
    ]


async def test_kept_text_is_the_whole_reply_as_the_context_held_it():
    context = LLMContext(messages=[{"role": "user", "content": "Hi"}])
    written = "Well.\n\nThe first sentence.\nThe sec"
    aggregator = WrittenReplyAggregator(context, written=lambda: written)
    spoken(aggregator, "Well.", " The first sentence.")
    await aggregator._add_aggregation_to_context()
    assert aggregator.kept_text == "Well.\n\nThe first sentence."
    # Readied to go on: the context changes, the text kept as it was then does not.
    aggregator.resume()
    assert context.messages[-1]["content"] == "Well.\n\nThe first sentence.\n"
    assert aggregator.kept_text == "Well.\n\nThe first sentence."
    # The rest joins the message, and the whole message is kept.
    written = "The second sentence.\n\nThe end."
    spoken(aggregator, "The second sentence.", " The end.")
    await aggregator._add_aggregation_to_context()
    whole = "Well.\n\nThe first sentence.\nThe second sentence.\n\nThe end."
    assert context.messages[-1]["content"] == aggregator.kept_text == whole
