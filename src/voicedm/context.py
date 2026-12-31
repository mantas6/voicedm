"""The context size a session's requests send: its choice, resolved to tokens.

A session chooses one of ``CONTEXT_SIZES`` or Max (``CONTEXT_MAX``), the largest
context its model was made for. Max is stored as that choice and resolved here, from
what the model's Ollama server reports (``Upstreams.context_limit``), so another
model or server gives another number by itself. Every request that uses the model
must send the same number (Ollama reloads the model for another one), so whatever
needs it resolves it once (a call at its start and when its model, server or
choice changes; a request of the API once) and hands that number on.

When the model's limit cannot be found (its server cannot be asked, or reports
none), Max uses ``CONTEXT_FALLBACK`` and says so: a guess at a larger number could
be more than the server's memory holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from loguru import logger

from voicedm.config import CONTEXT_FALLBACK, CONTEXT_MAX
from voicedm.upstream import UpstreamError, Upstreams, explain


@dataclass(frozen=True)
class Resolved:
    """A context size choice as tokens.

    ``tokens`` is what every request sends (``num_ctx``); ``limit`` the model's own
    largest context, if it was asked for and found; ``problem`` why Max could not
    use it, in plain words (``tokens`` is then ``CONTEXT_FALLBACK``).
    """

    tokens: int
    limit: int | None = None
    problem: str | None = None


def fallback_note(model: str, why: str) -> str:
    """Why Max uses the fallback for ``model``, and what it uses: for the page."""
    return (
        f"The largest context of the model “{model}” could not be found ({why}), so "
        f"Max uses {CONTEXT_FALLBACK:,} tokens."
    )


async def model_limit(upstreams: Upstreams, model: str, server: str | None) -> Resolved:
    """What Max is for ``model`` on ``server``: its own limit, or the fallback and
    why."""
    try:
        limit = await upstreams.context_limit(model, server)
    except UpstreamError as e:
        logger.warning(f"Cannot find the largest context of {model} on {server}: {e}")
        if e.kind == "status" and e.status == 404:
            why = "its server does not have it"
        else:
            why = explain(e, upstreams.service(server), model).rstrip(".")
            why = why[0].lower() + why[1:]
        return Resolved(CONTEXT_FALLBACK, None, fallback_note(model, why))
    if limit is None:
        logger.warning(f"{model} on {server} reports no largest context")
        why = "its server reports none for it"
        return Resolved(CONTEXT_FALLBACK, None, fallback_note(model, why))
    return Resolved(limit, limit)


async def resolve(upstreams: Upstreams, choice: int, model: str, server: str | None) -> Resolved:
    """The tokens for a session's ``choice``: the number itself, or for Max what
    ``model_limit`` finds (the server is asked only then)."""
    if choice != CONTEXT_MAX:
        return Resolved(choice)
    return await model_limit(upstreams, model, server)


def window_in_effect(
    tokens: int, limit: int | None, usage: dict[str, Any] | None, model: str, server: str
) -> int:
    """The context a session's requests really get: the ``tokens`` they send, or less
    where Ollama loads the model with less, which is the model's own ``limit``, or what
    a call saw it loaded with (``usage``, a session's ``context_usage``) when that
    was with the same model, server and size."""
    window = min(tokens, limit) if limit else tokens
    same = usage and (usage["model"], usage["server"], usage["asked"]) == (model, server, tokens)
    return min(window, usage["window"]) if usage and same else window
