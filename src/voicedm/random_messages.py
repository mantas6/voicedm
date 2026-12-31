"""Random messages: now and then the model also gets a line the owner wrote in
advance, next to what the user just said (such as "[Something unexpected happens.]"),
so its replies are less predictable.

The lines are kept in groups, the same for every session and set up in the page. A
group has a name, its own switch, a chance in percent and one or more messages; a
switch of the app as a whole turns the feature on (it is off by default).

On each message of the user (``draw``), every group that is on and has a message is
rolled against its own chance, apart from the others. If one hits, it is taken; if
several do, one of them, each as likely. One of its messages is then picked, each as
likely. So at most one random message goes with a message of the user. Where it goes
is one setting for all groups: right before the user's message, or right after it, in
the same request, so the model answers once.

Only the user's own words count, spoken or typed: a silence (see ``silence``) is no
message of theirs, nor is a photo sent without words (see
``bot.TurnRecorder.own_words``), nor is speech that gave no words. The further
requests of a reply that uses tools are part of that reply and draw nothing.

The message goes into the conversation as a user message of its own kind
(``storage.RANDOM``), stored with the text it was sent with, its place, and the name
its group had: later requests send it again as it was, so the start of the prompt
stays the same whatever becomes of the group, and the summary covers it. The page
shows it as a note of its own; it is never the session's title nor counted as said.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from loguru import logger

from voicedm.silence import SILENCE_MESSAGE_LENGTH, one_line

if TYPE_CHECKING:
    from voicedm.storage import Storage

# Where a random message goes: right before the user's message, or right after it.
BEFORE = "before"
AFTER = "after"
PLACEMENTS = (BEFORE, AFTER)
DEFAULT_PLACEMENT = BEFORE

# Limits of what a group can be set to.
GROUP_NAME_LENGTH = 100
# Characters of a message, as for the message a silence sends.
MESSAGE_LENGTH = SILENCE_MESSAGE_LENGTH
MAX_MESSAGES = 100
MAX_GROUPS = 50


class GroupInvalid(ValueError):
    """A group as given cannot be saved: ``message`` says why, in plain words."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class Group:
    """A group of random messages: its ``chance`` in percent is for the whole group."""

    name: str
    chance: int
    messages: tuple[str, ...] = ()
    enabled: bool = True
    id: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "chance": self.chance,
            "messages": list(self.messages),
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class Drawn:
    """The random message that goes with a message of the user: its text, the name of
    its group, and its place (one of ``PLACEMENTS``)."""

    text: str
    group: str
    placement: str = DEFAULT_PLACEMENT


def pick(groups: Iterable[Group], rng: random.Random) -> tuple[Group, str] | None:
    """A group and one of its messages, or None (see the module). ``rng`` is asked
    for one number per group that can be picked (``random``), then, on a hit, for the
    group if there are several (``choice``) and for the message."""
    hits = [
        g for g in groups if g.enabled and g.messages and rng.random() * 100 < g.chance
    ]  # ``random`` is below 1, so 100 always hits and 0 never does
    if not hits:
        return None
    group = hits[0] if len(hits) == 1 else rng.choice(hits)
    return group, rng.choice(group.messages)


async def draw(store: Storage, rng: random.Random) -> Drawn | None:
    """The random message to go with a message of the user now, if any. The settings
    are read each time, so a change in the page applies from the next message. A
    failure costs the random message, never the user's."""
    try:
        settings = await store.random_messages()
    except Exception:
        logger.exception("Cannot read the random messages; none is sent")
        return None
    if settings is None:
        return None
    placement, groups = settings
    picked = pick(groups, rng)
    if picked is None:
        return None
    group, text = picked
    return Drawn(text, group.name, placement)


def check_group(fields: Mapping[str, Any], stored: Group | None = None) -> Group:
    """A group from ``fields`` as the API takes them (a change of ``stored``, or a new
    group); ``GroupInvalid`` with the reason in plain words if it cannot be saved. A
    message is kept on one line, as it is sent."""
    group = stored or Group(name="", chance=-1)
    if stored is None:
        missing = [what for what in ("name", "chance", "messages") if what not in fields]
        if missing:
            raise GroupInvalid(f"A group needs its {missing[0]}.")
    if "name" in fields:
        group = replace(group, name=_name(fields["name"]))
    if "chance" in fields:
        chance = fields["chance"]
        if not isinstance(chance, int) or isinstance(chance, bool) or not 0 <= chance <= 100:
            raise GroupInvalid("The chance must be a whole number from 0 to 100.")
        group = replace(group, chance=chance)
    if "messages" in fields:
        group = replace(group, messages=_messages(fields["messages"]))
    if "enabled" in fields:
        if not isinstance(fields["enabled"], bool):
            raise GroupInvalid("Whether the group is on must be true or false.")
        group = replace(group, enabled=fields["enabled"])
    return group


def _name(value: Any) -> str:
    if not isinstance(value, str):
        raise GroupInvalid("The name must be text.")
    name = one_line(value)
    if not name:
        raise GroupInvalid("The name is needed.")
    if len(name) > GROUP_NAME_LENGTH:
        raise GroupInvalid(f"The name is too long: at most {GROUP_NAME_LENGTH} characters.")
    return name


def _messages(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(text, str) for text in value):
        raise GroupInvalid("The messages must be a list of texts.")
    messages = tuple(text for text in map(one_line, value) if text)
    if not messages:
        raise GroupInvalid("A group needs at least one message.")
    if len(messages) > MAX_MESSAGES:
        raise GroupInvalid(f"A group can have at most {MAX_MESSAGES} messages.")
    if any(len(text) > MESSAGE_LENGTH for text in messages):
        raise GroupInvalid(f"A message is too long: at most {MESSAGE_LENGTH} characters.")
    return messages
