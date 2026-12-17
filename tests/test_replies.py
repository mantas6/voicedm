"""What the context keeps of a reply: the model's own text for what was spoken."""

import pytest

from voicedm.replies import written_prefix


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
