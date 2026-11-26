"""Turn the actions a model writes between asterisks into Chatterbox's sound tags.

Chatterbox's Turbo model voices a handful of tags, such as ``[laugh]``, as the sound
itself. Models rarely write those tags when told to, but many write actions such as
``*laughs*`` unasked, and a TTS engine reads those aloud as words. ``with_sound_tags``
rewrites the actions that match one of the tags, for the text sent to Chatterbox only.
Everything else, including actions with no matching tag, is left exactly as it is.
"""

from __future__ import annotations

import re

# An action longer than this many words says more than a sound, so it is left alone.
MAX_ACTION_WORDS = 4

# One span between single asterisks, on one line and not inside a word or a formula:
# ``*laughs*`` but not ``**bold**``, ``2*3*4`` or ``* a list item``.
ACTION = re.compile(r"(?<![*\w])\*(?![\s*])([^*\n]*?)(?<!\s)\*(?![*\w])")
# A word, with its inner apostrophes and hyphens: ``don't`` and ``well-known`` are one.
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
SHH = re.compile(r"sh{2,}")
VOWELS = "aeiou"


def third_person(verb: str) -> str:
    if verb.endswith(("sh", "ch", "s", "x", "z")):
        return verb + "es"
    if verb.endswith("y") and verb[-2] not in VOWELS:
        return verb[:-1] + "ies"
    return verb + "s"


def stems(verb: str) -> set[str]:
    """What ``ing`` and ``ed`` attach to: ``smil``, and both ``nod`` and ``nodd``.

    Whether a final consonant doubles depends on stress (``nodding``, ``whispering``);
    offering both spellings is simpler, and the wrong one is not a word anyone writes.
    """
    found = {verb.removesuffix("e")}
    ends_consonant_vowel_consonant = (
        len(verb) >= 3
        and verb[-1] not in VOWELS + "wxy"
        and verb[-2] in VOWELS
        and verb[-3] not in VOWELS
    )
    if ends_consonant_vowel_consonant:
        found.add(verb + verb[-1])
    return found


def verb_forms(verb: str) -> set[str]:
    endings = {stem + ending for stem in stems(verb) for ending in ("ing", "ed")}
    return {verb, third_person(verb)} | endings


# The words that stand for each of Chatterbox's tags.
SOUNDS = {
    "laugh": verb_forms("laugh") | verb_forms("giggle") | {"laughter"},
    "chuckle": verb_forms("chuckle") | verb_forms("snicker"),
    "sigh": verb_forms("sigh"),
    "gasp": verb_forms("gasp"),
    "cough": verb_forms("cough"),
    "sniff": verb_forms("sniff") | verb_forms("sniffle"),
    "groan": verb_forms("groan") | verb_forms("moan"),
    "shush": verb_forms("shush"),
}
TAG_OF = {word: tag for tag, words in SOUNDS.items() for word in words}
CLEAR = verb_forms("clear")


def words_of(action: str) -> list[str]:
    return WORD.findall(action.lower())


def sound_tags(action: str) -> list[str]:
    """The tags for the sounds an action names, in the order it names them."""
    words = words_of(action)
    if not words or len(words) > MAX_ACTION_WORDS:
        return []
    tags: list[str] = []
    for position, word in enumerate(words):
        tag = TAG_OF.get(word)
        if tag is None and SHH.fullmatch(word):
            tag = "shush"
        if tag is None and word in CLEAR and "throat" in words[position + 1 :]:
            tag = "clear throat"
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def is_sound(span: str, before: str, after: str) -> bool:
    """Whether a span that names a sound is the sound, not a word of the sentence.

    ``before`` and ``after`` are the text around the span. A single word that follows a
    word and is followed by the rest of the sentence is part of it: ``Don't *laugh* at
    me``.
    """
    follows_a_word = before.rstrip()[-1:].isalnum()
    sentence_goes_on = after.lstrip()[:1].islower()
    return len(words_of(span)) > 1 or not (follows_a_word and sentence_goes_on)


def with_sound_tags(text: str) -> str:
    """``text`` with each action that names a Chatterbox sound replaced by its tag."""

    def replace(match: re.Match[str]) -> str:
        before, after = text[: match.start()], text[match.end() :]
        tags = sound_tags(match.group(1)) if is_sound(match.group(1), before, after) else []
        return " ".join(f"[{tag}]" for tag in tags) if tags else match.group(0)

    return ACTION.sub(replace, text)
