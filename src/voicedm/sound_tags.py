"""Ask the model for Chatterbox's sound tags, and clean the tags it writes.

Chatterbox's Turbo model performs nine tags, such as ``[laugh]``, as the sound itself,
when they are written exactly so: in square brackets, lower case. Any other text in
brackets (``[smile]``, ``[Laugh]``, ``[clears throat]``) is read aloud as words.

With a session's ``sound_tags`` setting on, an instruction that lists the tags is added
to the end of its system prompt (``spoken_system_prompt``), and the text of each
sentence sent to Chatterbox goes through ``clean_tags`` first:

- A known tag stays as it is.
- A near miss becomes the tag it means: ``[Laugh]``, ``[laughs]``, ``[laughing]``,
  ``[clears throat]``, ``[chuckles softly]``, and the words the conversion of actions
  between asterisks (``expressions``) takes for a sound: ``[giggles]`` is ``[laugh]``.
- Other short text in brackets, up to four words of letters (``[shrug]``,
  ``[smiles warmly]``), is left out, and the spaces and punctuation around it are
  tidied.
- Longer text, or text with digits or other signs (``[1]``, ``[see section 2]``, a
  markdown link ``[text](url)``), is content and stays.
- A tag cut off by the end of the text (``[clear thro``) is left out.

Only the request changes: the transcript and the history keep the tags as written.
This is separate from ``expressions``; with both on, actions are converted first, and
the tags that makes are known ones.
"""

from __future__ import annotations

import re

from voicedm.expressions import SOUNDS, WORD
from voicedm.expressions import sound_tags as action_tags

# The tags Chatterbox performs, from the sounds the conversion of actions knows.
# ``[clear throat]``, the one of two words, is found there by its words rather than
# listed; it goes after the cough.
_SINGLE = list(SOUNDS)
_AFTER_COUGH = _SINGLE.index("cough") + 1
TAGS: tuple[str, ...] = (*_SINGLE[:_AFTER_COUGH], "clear throat", *_SINGLE[_AFTER_COUGH:])

# Without the part about "oh" and "wow", replies in a test had about a quarter fewer
# spoken exclamations with the instruction than without it; with it, as many.
DEFAULT_SOUND_TAG_PROMPT = (
    "You can make a sound with your voice by writing one of these exact tags: "
    + ", ".join(f"[{tag}]" for tag in TAGS)
    + ". Use one only where a person would really make that sound; it adds to your "
    'words, so still say "oh" or "wow" where you would, and write no other stage '
    "directions or actions."
)
# Characters a session's own instruction may have.
SOUND_TAG_PROMPT_LENGTH = 2000

# Text in brackets on one line, but not the text of a markdown link, ``[text](url)``.
BRACKETS = re.compile(r"\[([^\[\]\n]*)\](?!\()")
# Brackets opened and not closed before the end of the text.
OPEN_BRACKET = re.compile(r"\[([^\[\]\n]*)$")
# What can be a tag: one to four words of letters (``don't`` and ``well-known`` are one).
TAG_WORDS = re.compile(rf"\s*{WORD.pattern}(?:\s+{WORD.pattern}){{0,3}}\s*")
# Stands for a tag left out until the text around it is tidied.
GAP = "\0"
GAPS = re.compile(rf"\s*{GAP}(?:\s*{GAP})*\s*")
SENTENCE_END = ".!?…"
PAUSE = ",;:"
DASHES = "–—"


def stored_sound_tag_prompt(text: str | None) -> str | None:
    """What to store of an instruction the user wrote: None (the built-in one) for
    none, an empty one or the built-in one, so that a better built-in one later
    reaches the sessions that never changed it."""
    if text is None or not text.strip() or text.strip() == DEFAULT_SOUND_TAG_PROMPT:
        return None
    return text


def effective_sound_tag_prompt(stored: str | None) -> str:
    """The instruction in use for a stored value: the session's own, else the built-in
    one."""
    return stored.strip() if stored and stored.strip() else DEFAULT_SOUND_TAG_PROMPT


def spoken_system_prompt(
    system_prompt: str, sound_tags: bool = False, sound_tag_prompt: str | None = None
) -> str:
    """The system prompt the replies are asked with: the session's own, and with
    ``sound_tags`` on the instruction in use for them (``sound_tag_prompt`` as stored)
    after a blank line. The session's own text is never changed."""
    if not sound_tags:
        return system_prompt
    instruction = effective_sound_tag_prompt(sound_tag_prompt)
    own = system_prompt.rstrip()
    return f"{own}\n\n{instruction}" if own.strip() else instruction


def clean_tag(inner: str) -> str | None:
    """What becomes of the text in a pair of brackets: the tags it stands for, None to
    leave it out, or the brackets as they are."""
    if inner in TAGS:
        return f"[{inner}]"
    if not TAG_WORDS.fullmatch(inner):
        return f"[{inner}]"
    tags = action_tags(inner.replace("-", " "))
    return " ".join(f"[{tag}]" for tag in tags) if tags else None


def joined(before: str, after: str) -> str:
    """The text on both sides of a tag that was left out, with tidy spaces and
    punctuation: ``Sure, [shrugs].`` is ``Sure.``, ``[smiles] Hi.`` is ``Hi.``"""
    if not before:
        return after.lstrip(PAUSE + DASHES + " ")
    if not after:
        return before.rstrip(PAUSE + DASHES + " ")
    if after[0] in SENTENCE_END + PAUSE + ")":
        if before[-1] in PAUSE + DASHES:
            before = before[:-1].rstrip()
        elif before[-1] in SENTENCE_END and after[0] in PAUSE + ".":
            after = after[1:].lstrip()
        return before + after
    if before[-1] in DASHES and after[0] in DASHES:
        after = after[1:].lstrip()
    return f"{before} {after}"


def clean_tags(text: str) -> str:
    """``text`` with the tags in brackets cleaned for Chatterbox (see the module).

    Text with nothing left out comes back as it was. When something was left out and
    no letter or digit is left, the result is empty: there is nothing to say.
    """

    def replace(match: re.Match[str]) -> str:
        cleaned = clean_tag(match.group(1))
        return GAP if cleaned is None else cleaned

    def cut_off(match: re.Match[str]) -> str:
        inner = match.group(1)
        return GAP if not inner.strip() or TAG_WORDS.fullmatch(inner) else match.group(0)

    cleaned = OPEN_BRACKET.sub(cut_off, BRACKETS.sub(replace, text))
    if GAP not in cleaned:
        return cleaned
    parts = GAPS.split(cleaned)
    result = parts[0]
    for part in parts[1:]:
        result = joined(result, part)
    return result if any(c.isalnum() for c in result) else ""
