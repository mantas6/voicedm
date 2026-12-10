"""Turn the actions a model writes between asterisks into Chatterbox's sound tags.

Chatterbox's Turbo model voices a handful of tags, such as ``[laugh]``, as the sound
itself. Models rarely write those tags when told to, but many write actions such as
``*laughs*`` unasked, and a TTS engine reads those aloud as words. ``with_sound_tags``
rewrites the actions that match one of the tags, for the text sent to Chatterbox only.
Everything else, including actions with no matching tag, is left exactly as it is.

Each sentence of a reply is rewritten on its own, as it is spoken. An action with a full
stop inside, ``*sighs.* Fine.``, reaches it cut in two (``*sighs.`` and ``* Fine.``), so
an action that is still open where the text ends counts as one. Where the action ends a
line, its closing asterisk is a sentence of its own, with nothing to say
(``says_nothing``); Chatterbox still returns a second or more of audio for it.
"""

from __future__ import annotations

import re

# A short action is all sound and manner: any sound it names is voiced (``*lets out a
# sigh*``). A longer one is mostly narration (``*laughs and waves a hand*``) and is voiced
# only if one of its clauses starts with the sound.
MAX_ACTION_WORDS = 4

# One span between single asterisks, on one line and not inside a word or a formula:
# ``*laughs*`` but not ``**bold**``, ``2*3*4`` or ``* a list item``.
ACTION = re.compile(r"(?<![*\w])\*(?![\s*])([^*\n]*?)(?<!\s)\*(?![*\w])")
# An action whose closing asterisk was cut off with the rest of the reply: it opens like
# one and runs to the end of the text, which ends a sentence (``*She sniffs loudly.``).
OPEN_ACTION = re.compile(r"(?<![*\w])\*(?![\s*])([^*\n]*[.!?…][\"”’)]*)\s*$")
# Where a long action's clauses end: punctuation, a dash between words, and the words
# that join clauses.
CLAUSE_BREAK = re.compile(r"[,;:.!?…()\"“”]+|\s[-–—]+\s|[–—]+|\b(?:and|then|but|while)\b", re.I)
# A word, with its inner apostrophes and hyphens: ``don't`` and ``well-known`` are one.
WORD = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")
SHH = re.compile(r"sh{2,}")
LETTER_OR_DIGIT = re.compile(r"[^\W_]")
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


# The verbs whose forms stand for each of Chatterbox's tags.
SOUND_VERBS = {
    "laugh": ("laugh", "giggle"),
    "chuckle": ("chuckle", "snicker"),
    "sigh": ("sigh",),
    "gasp": ("gasp",),
    "cough": ("cough",),
    "sniff": ("sniff", "sniffle"),
    "groan": ("groan", "moan"),
    "shush": ("shush",),
}
SOUNDS = {tag: set().union(*map(verb_forms, verbs)) for tag, verbs in SOUND_VERBS.items()}
SOUNDS["laugh"].add("laughter")
TAG_OF = {word: tag for tag, words in SOUNDS.items() for word in words}
CLEAR = verb_forms("clear")
# The plain verbs, which can also be words said to someone (``*Laugh all you want*``).
PLAIN = {verb for verbs in SOUND_VERBS.values() for verb in verbs} | {"clear"}
# Who does the action, at the start of a clause (or a name: ``Sam sighs``).
SUBJECTS = {"she", "he", "they", "i"}
# Verbs that put the sound after them: ``lets out a sigh``, ``gives a nervous little
# laugh``, ``breaks into a coughing fit``.
LEAD_INS = set().union(*map(verb_forms, ("let", "give", "break", "burst"))) | {"gave", "broke"}
LEAD_IN_REACH = 4  # words from the lead-in verb to the sound
# Or the sound ends a list of describing words split by commas, which the clauses split
# apart: ``lets out a long, dramatic, but very sincere sigh``. The list is one word
# between commas, then at most two more; the sound ends it, before a break or the end.
# A word such as ``her`` or ``the`` starts something else (``a breath, her laughter``).
LISTED_WORD = r"(?!(?:an?|the|her|his|their|my|your|its|our)\b)[^\W\d_]+(?:['’-][^\W\d_]+)*"
LISTED_SOUND = re.compile(
    rf"\s+(?:(?:out|into)\s+)?(?:an?|one|another)\s+(?:{LISTED_WORD},\s+){{1,4}}"
    rf"(?:(?:and|but)\s+)?(?:{LISTED_WORD}\s+){{0,2}}({LISTED_WORD})"
    r"(?=\s*(?:[,;:.!?…()\"“”*]|$|\s[-–—]|(?:and|then|but|while)\b))",
    re.I,
)
# Capitalised words at the start of a clause that are not someone doing the action.
NOT_A_NAME = re.compile(r"an?|the|her|his|their|my|your|its|our|you|we|this|that|there", re.I)


def words_of(action: str) -> list[str]:
    return WORD.findall(action.lower())


def sound_of(word: str, later: list[str]) -> str | None:
    """The tag ``word`` stands for; ``later`` are the words after it (``clears ...
    throat``)."""
    if word in TAG_OF:
        return TAG_OF[word]
    if SHH.fullmatch(word):
        return "shush"
    if word in CLEAR and "throat" in later:
        return "clear throat"
    return None


def sound_tags(action: str) -> list[str]:
    """The tags for the sounds an action names, in the order it names them."""
    words = words_of(action)
    if len(words) > MAX_ACTION_WORDS:
        return long_action_tags(action)
    tags: list[str] = []
    for position, word in enumerate(words):
        tag = sound_of(word, words[position + 1 :])
        if tag and tag not in tags:
            tags.append(tag)
    return tags


def long_action_tags(action: str) -> list[str]:
    """The tags for the clauses of a long action that start with a sound, in order.

    Narration does not ask questions: ``*Laughing at me already, are you?*`` is said.
    """
    if "?" in action:
        return []
    tags: list[str] = []
    start = 0
    for found in [*CLAUSE_BREAK.finditer(action), None]:
        end = found.start() if found else len(action)
        tag = clause_sound(action[start:end], action[start:])
        if tag and tag not in tags:
            tags.append(tag)
        start = found.end() if found else end
    return tags


def clause_sound(clause: str, onwards: str = "") -> str | None:
    """The tag for the sound a clause of a long action starts with, if it does.

    ``laughs``, ``She sighs heavily``, ``Sam lets out a laugh``, ``then coughs into it``;
    not ``waits for him to stop laughing`` or ``Her laughter fades``. ``onwards`` is the
    action from the clause on, for a sound that a lead-in puts past the clause's end.
    """
    found = WORD.findall(clause)
    has_subject = bool(found) and (found[0].lower() in SUBJECTS or is_name(found[0], found[1:]))
    words = [word.lower() for word in found[has_subject:]]
    if words and (words[0] == "still" or words[0].endswith("ly")):
        words = words[1:]  # ``still chuckling``, ``she softly laughs``
    if not words:
        return None
    first, rest = words[0], words[1:]
    if first in LEAD_INS:
        for position, word in enumerate(rest[:LEAD_IN_REACH]):
            if tag := sound_of(word, rest[position + 1 :]):
                return tag
        # Only a subject or an adverb comes before the lead-in, so this finds it.
        lead_in = re.search(rf"\b{first}\b", onwards, re.I)
        listed = lead_in and LISTED_SOUND.match(onwards, lead_in.end())
        return sound_of(listed.group(1).lower(), []) if listed else None
    if first in PLAIN and not has_subject:
        return None
    return sound_of(first, rest)


def is_name(word: str, rest: list[str]) -> bool:
    """Whether ``word``, followed by ``rest``, names who does the action: ``Sam sighs``,
    but not ``Laughs softly``, ``Her laughter`` or ``Sam's eyes``."""
    lower = word.lower()
    return (
        word[:1].isupper()
        and bool(rest)
        and not any(mark in word for mark in "'’")
        and not NOT_A_NAME.fullmatch(word)
        and lower not in LEAD_INS
        and sound_of(lower, []) is None
    )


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
        before, after = match.string[: match.start()], match.string[match.end() :]
        tags = sound_tags(match.group(1)) if is_sound(match.group(1), before, after) else []
        return " ".join(f"[{tag}]" for tag in tags) if tags else match.group(0)

    return OPEN_ACTION.sub(replace, ACTION.sub(replace, text))


def says_nothing(text: str) -> bool:
    """Whether ``text`` has no word in it: ``*``, ``)*`` or ``...``."""
    return not LETTER_OR_DIGIT.search(text)
