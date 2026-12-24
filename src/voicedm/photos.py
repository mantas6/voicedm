"""Photos sent into a call: described by a model that can see, and put into the call
as the user's turn.

The model the user talks to usually cannot see. So a photo goes, alone, to a model
that can (the photo model, on one of the Ollama servers: a setting of the app, not of
a session), with the photo prompt and nothing of the conversation, in one request
that is not streamed. Its
description, wrapped so the chat model knows it is a description of a photo and not
words the user said (``wrap``, in a wording the owner can change), goes into the call
the way a typed message does, and is stored as a user message of its own kind
(``storage.PHOTO``). The picture itself
is held in memory for that one request only: it is never stored, logged or put into
the conversation.
"""

from __future__ import annotations

import base64
import re
import time

from loguru import logger

from voicedm.config import KEEP_ALIVES, REASONING_OFF
from voicedm.upstream import (
    QUOTED,
    UpstreamError,
    Upstreams,
    explain,
    think_option,
    think_refused,
)

# The prompt the photo model gets with the photo, unless the owner set their own.
# Tried on a small model that can see with drawn shapes, a sign and a bar chart: each
# description named what was there, read the writing word for word, and stayed in
# plain sentences of 50 to 90 words.
DEFAULT_PHOTO_PROMPT = (
    "Describe this photo for someone in a voice conversation who cannot see it. Say "
    "what it shows: the main subject, the setting, any people and what they are doing, "
    "and the colours or details that stand out. If there is writing in it, such as a "
    "sign, a label, a screen or a page, give the writing word for word. Write plain "
    "sentences, with no lists, headings or markdown. Keep it under 120 words. Describe "
    "only what you can see."
)
# Characters the owner's own prompt may have.
PHOTO_PROMPT_LENGTH = 2000
# The largest photo taken, in bytes. The page sends a JPEG with a long side of about
# 1568 pixels, usually well under a megabyte; this leaves room for a sharp, busy one
# and for a client that does not scale.
MAX_PHOTO_BYTES = 10 * 1024 * 1024
# Seconds the photo model has to answer. On a server without a graphics card a small
# model took 20 to 35 seconds for a description, loading it included; a larger one
# takes longer.
PHOTO_TIMEOUT = 180.0
# Tokens of description at most: the prompt asks for under 120 words.
PHOTO_REPLY_TOKENS = 600
# Whether the photo model reasons before it describes (a setting with it), as for a
# session's model (``config.REASONINGS``): "off" by default, as before the setting.
# Reasoning made a small model that sees take two to three times as long for a
# description (40 to 45 seconds instead of 15 on a server without a graphics card) and
# wrote 450 to 550 tokens of it before the description.
PHOTO_REASONING = REASONING_OFF
# Ollama counts the reasoning in ``num_predict``: with the cap for a description alone
# that model's description of a chart was cut off after 14 words. A request that may be
# reasoned (on, or the model's default) gets room for it, and the time to write it.
PHOTO_REASONING_TOKENS = 2048
PHOTO_REASONING_TIMEOUT = 300.0
# Context the photo request asks an Ollama server for, for a photo model other than
# the call's chat model: the picture takes some hundreds to a few thousand tokens,
# by model and size. The call's own model keeps the call's size, so it is not
# reloaded for it.
PHOTO_CONTEXT = 8192
# Seconds an Ollama server keeps a photo model other than the chat model loaded after
# a description, as the owner chooses (a setting with the photo model): the times a
# session's model can be kept, and 0, unloaded right after the description. By
# default five minutes: photos tend to come a few at a time, so the next one need not
# wait for the model to load again, and after that its memory is free again for the
# chat model. (Ollama would unload it for the chat model sooner if both did not fit,
# but only once the chat model is asked for, and that reply then waits.)
PHOTO_KEEP_ALIVES = (0, *KEEP_ALIVES)
PHOTO_KEEP_ALIVE = 300

# What the chat model gets for a photo, unless the owner wrote their own wording (a
# setting with the photo model): a note in brackets, as for a silence, saying that
# what follows was written by another model about a photo, and is not the user's
# words.
PHOTO_INTRO = (
    "[The user sent a photo. Another model looked at it and described it; this "
    "description is not the user's words: "
)
# A photo the page took by itself in continuous mode, after the bot's last reply:
# the camera's view now, which may well be the same as the last one (the first of a
# run goes as a photo the user sent). Told each time that the user sent a photo, a
# small model described the same sign again every turn in a call ("The picture is of a
# yellow sign on a gray post that says the bridge is closed…"); told this, it said
# "Still the same sign." and, when the view changed, "Now there is a bar chart showing
# apples sold."
CAMERA_INTRO = (
    "[What the user's camera shows now, taken by itself after your last reply; it may "
    "show the same as before. Another model looked at it and described it; this "
    "description is not the user's words. Say what is new or changed, briefly; if "
    "nothing is, say so in a few words or go on with the conversation: "
)
PHOTO_END = "]"
# Where the description goes in a wording: once, as the owner writes it.
DESCRIPTION = "{description}"
DEFAULT_PHOTO_WORDING = f"{PHOTO_INTRO}{DESCRIPTION}{PHOTO_END}"
DEFAULT_CAMERA_WORDING = f"{CAMERA_INTRO}{DESCRIPTION}{PHOTO_END}"
# Characters the owner's own wording may have, as for the photo prompt.
PHOTO_WORDING_LENGTH = PHOTO_PROMPT_LENGTH
# A stored message holds each photo in the built-in wording, whatever wording the
# chat model got: the description is on one line with no brackets of its own
# (``tidy``), so the page, titles and the summary find it again by these intros. The
# text the model got is the message's context text (see ``bot.TurnRecorder``), so a
# later call starts from it byte for byte, and a wording changed later leaves it be.
_WRAPPED = re.compile(
    "(?:" + re.escape(PHOTO_INTRO) + "|" + re.escape(CAMERA_INTRO) + r")([^\]]*)"
    + re.escape(PHOTO_END)
)  # fmt: skip

# The kinds of picture taken, by how their bytes start: what every model server reads.
_SIGNATURES = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}


def picture_type(data: bytes) -> str | None:
    """The media type of a JPEG or PNG picture, from its first bytes; None for
    anything else."""
    for start, media in _SIGNATURES.items():
        if data.startswith(start):
            return media
    return None


def own_text(text: str | None, default: str) -> str | None:
    """The owner's text for a setting with a built-in one, as it is stored: None (the
    built-in one) for none, empty text or the built-in text, so a better built-in text
    later reaches an owner who never changed it."""
    if text is None or not text.strip() or text.strip() == default:
        return None
    return text.strip()


def stored_photo_prompt(text: str | None) -> str | None:
    return own_text(text, DEFAULT_PHOTO_PROMPT)


def effective_photo_prompt(stored: str | None) -> str:
    return stored or DEFAULT_PHOTO_PROMPT


def wording_problem(text: str | None) -> str | None:
    """Why the owner's wording for a photo cannot be used, in plain words; None if it
    can (or is none: the built-in one). The description goes where ``DESCRIPTION``
    is, so it must be there exactly once; other braces are the owner's own text."""
    if not own_text(text, ""):
        return None
    found = text.count(DESCRIPTION)
    if found == 0:
        return f"Put {DESCRIPTION} in the text where the photo's description goes."
    if found > 1:
        return f"Put {DESCRIPTION} in the text only once: the description goes there once."
    return None


def tidy(description: str) -> str:
    """A description as it goes into the call: without reasoning a model wrote into
    it, on one line, with round brackets for square ones."""
    # Here, not at the top: storage uses this module for titles, and memory brings
    # the whole pipeline with it.
    from voicedm.memory import clean_summary

    text = " ".join(clean_summary(description).split())
    return text.replace("[", "(").replace("]", ")")


def wrap(description: str, *, continuous: bool = False, wording: str | None = None) -> str:
    """The user's turn for a photo with ``description`` (tidied, see ``tidy``): one
    the user took, or with ``continuous`` one the page took by itself after a reply,
    in ``wording`` (the owner's, with ``DESCRIPTION`` once) or else the built-in one
    for it. The same description and wording give the same text, byte for byte, as the
    context and the model's cache of it rely on. Without ``wording`` it is also the
    form a message is stored in (see ``_WRAPPED``)."""
    if wording is None:
        wording = DEFAULT_CAMERA_WORDING if continuous else DEFAULT_PHOTO_WORDING
    before, _, after = wording.partition(DESCRIPTION)
    return f"{before}{description}{after}"


def shown(text: str) -> str:
    """``text`` with each photo in it as "Photo: <description>", for a title."""
    return _WRAPPED.sub(lambda m: f"Photo: {m.group(1)}", text)


async def describe(
    upstreams: Upstreams,
    server: str,
    model: str,
    prompt: str,
    picture: bytes,
    *,
    context_size: int,
    keep_alive: int,
    reasoning: str = PHOTO_REASONING,
) -> str:
    """The description ``model`` on the Ollama server ``server`` gives of
    ``picture``, tidied.

    One request, not streamed, with the prompt and the picture (base64, in the
    message's ``images``) and nothing else. ``reasoning`` is the photo setting: "off"
    asks the model not to reason, "on" to reason, "default" sends nothing. A server
    that refuses the option (a model that cannot reason, asked to) is asked once more
    without it. Any reasoning comes apart from the description and is dropped. Raises
    ``UpstreamError``.
    """
    message = {
        "role": "user",
        "content": prompt,
        "images": [base64.b64encode(picture).decode("ascii")],
    }
    think = think_option(reasoning)
    reasoned = think is not False
    started = time.monotonic()
    while True:
        try:
            text = await upstreams.chat(
                model,
                [message],
                PHOTO_REASONING_TIMEOUT if reasoned else PHOTO_TIMEOUT,
                server,
                context_size=context_size,
                keep_alive=keep_alive,
                think=think,
                reply_tokens=PHOTO_REASONING_TOKENS if reasoned else PHOTO_REPLY_TOKENS,
            )
            break
        except UpstreamError as e:
            if think is None or not think_refused(e):
                raise
            logger.info(f"{server} refused the reasoning option for {model}; asking without")
            think = None
    description = tidy(text)
    logger.info(
        f"Described a photo of {len(picture) // 1024} KB with {model} ({server}) "
        f"in {time.monotonic() - started:.1f}s: {len(description.split())} words"
    )
    return description


def no_description(model: str, reasoning: str) -> str:
    """Why there is no description, for the page: a model that may have reasoned can
    have spent its whole answer on that."""
    if reasoning == REASONING_OFF:
        return f"The model “{model}” gave no description of the photo."
    return (
        f"The model “{model}” gave no description of the photo: it may have spent its "
        "whole answer reasoning. Set Reasoning to Off in Settings, under Photos."
    )


def explain_photo(error: UpstreamError, service: str, model: str) -> str:
    """A message for the page about a photo the photo model could not describe.
    A refusal that speaks of pictures means the model cannot see them: Ollama's for a
    model without ``vision``."""
    if error.kind in ("status", "error") and error.status and 400 <= error.status < 500:
        detail = QUOTED.sub("", error.detail).lower()
        if error.status != 404 and ("image" in detail or "vision" in detail):
            return (
                f"The model “{model}” cannot see pictures. Choose another photo model in Settings."
            )
    return f"The photo could not be described. {explain(error, service, model)}"
