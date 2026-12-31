"""Speech that gives no words: a cough, a knock, a word the speech recogniser does
not catch.

Voice detection hears it as speech, so it starts a user turn, which stops the voice
at once, as any speech does. Once the recogniser has finished every piece of that
speech without finding a word, the turn ends with nothing said (``SpeechStopStrategy``):
after Pipecat's usual pause of 0.6 seconds from the end of the speech, or when the
last piece is transcribed, whichever is later. Without this, such a turn ended only
after five seconds without speech (Pipecat's ``user_turn_stop_timeout``, still there
as a fallback).

Nothing then goes to the model and nothing is stored (``UnheardUserAggregator``). If
the speech cut off a reply, the reply goes on: the model gets the same request as
before, ending with the reply as far as it was spoken, and Ollama continues that last
assistant message (see ``replies``). If there was no reply to go on with, nothing
happens.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from loguru import logger
from pipecat.frames.frames import (
    ControlFrame,
    Frame,
    LLMContextFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.frame_processor import FrameDirection
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import (
    SpeechTimeoutUserTurnStopStrategy,
)

from voicedm.random_messages import BEFORE, Drawn

# Times in a row a reply goes on after speech without words, with no words from the
# user in between; after that the reply stays cut off and the call waits for the user.
MAX_RESUMES_IN_A_ROW = 3


@dataclass
class SegmentTranscribedFrame(ControlFrame):
    """The speech recogniser has finished a piece of speech (one stretch between voice
    detection's start and stop), whether it found words in it or not. It comes after
    the piece's transcription, if any, and no interruption drops it."""

    interruptible: bool = field(default=False, init=False)


class SpeechStopStrategy(SpeechTimeoutUserTurnStopStrategy):
    """Pipecat's end of turn after a pause in speech, which also ends a turn that gave
    no words: once voice detection has heard the user stop, the pause has passed and
    the recogniser has finished every piece of speech (``SegmentTranscribedFrame``)
    without a word. While a piece is still being transcribed, the turn stays open, so
    late words still count."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._untranscribed = 0  # pieces of speech the recogniser has not finished

    async def process_frame(self, frame: Frame):
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._untranscribed += 1
        result = await super().process_frame(frame)
        if isinstance(frame, SegmentTranscribedFrame):
            self._untranscribed = max(0, self._untranscribed - 1)
            await self._maybe_report_user_turn_stopped()
        return result

    async def _maybe_report_user_turn_stopped(self) -> None:
        if (
            not self._text
            and self._vad_stopped
            and not self._vad_user_speaking
            and self._user_speech_wait_done
            and self._untranscribed == 0
        ):
            await self.report_user_turn_stopped()
            return
        await super()._maybe_report_user_turn_stopped()


class UnheardUserAggregator(LLMUserAggregator):
    """The user aggregator, for which a turn without words asks the model nothing.

    Pipecat's aggregator answers such a turn with a prompt of its own that asks the
    model to have the user say it again. Here it only lets a reply the speech cut off
    go on, and only when there is a user message to reply to: the request is the
    context as it is, which ends with the reply as far as it was spoken (``resume``
    gets it ready to be continued), or with the user message the reply was for, if
    none of it was spoken. ``on_unheard`` is called for each such turn, with whether
    the reply goes on.

    A turn cuts off a reply if it starts after a reply has been asked for (a context
    frame from here, whatever the turn came from) and before that reply has ended
    (``reply_ended``, from the assistant aggregator once the reply's end has been
    played). Pipecat's own notion of it is not used: it counts the bot as waiting for
    the user whenever the voice falls quiet, between sentences too.

    A message of the user can go with a random one (see ``random_messages``): ``draw``
    is asked for it with the message's text, once, when the message is about to go to
    the model. The two go into the context side by side, before the request that
    answers both, and ``on_drawn`` is called then. A reply that goes on, a silence and
    the later requests of a reply that uses tools do not come through here, so they
    draw none; words left over as the call ends get no reply, and draw none either.
    ``drawn_with`` then says, for each message as ``on_user_turn_message_added``
    reports it, what went with it.
    """

    def __init__(
        self,
        context: LLMContext,
        *,
        resume: Callable[[], None],
        on_unheard: Callable[[bool], Awaitable[None]] | None = None,
        draw: Callable[[str], Awaitable[Drawn | None]] | None = None,
        on_drawn: Callable[[Drawn], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(context, **kwargs)
        self._resume = resume
        self._on_unheard = on_unheard
        self._draw = draw
        self._on_drawn = on_drawn
        self._after: Drawn | None = None  # goes in after the user message under way
        # What went with each user message whose event has not been handled yet.
        self._went_with: deque[Drawn | None] = deque()
        self._ending = False
        self._asked = False  # a reply has been asked for and has not ended
        self._cuts = False  # the user turn under way started while one had not

    def reply_ended(self) -> None:
        self._asked = False

    async def push_context_frame(
        self, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> LLMContextFrame:
        if direction == FrameDirection.DOWNSTREAM:
            self._asked = True
        return await super().push_context_frame(direction)

    def drawn_with(self) -> Drawn | None:
        """The random message that went with the next user message to be reported."""
        return self._went_with.popleft() if self._went_with else None

    def _add_drawn(self, drawn: Drawn) -> None:
        self._context.add_message({"role": "user", "content": drawn.text})
        if self._on_drawn:
            self._on_drawn(drawn)

    async def _maybe_emit_user_turn_stopped(
        self, strategy=None, on_session_end: bool = False, run_llm: bool = True
    ) -> None:
        self._ending = self._ending or on_session_end
        await super()._maybe_emit_user_turn_stopped(strategy, on_session_end, run_llm)

    async def _push_aggregation(self, *, run_llm: bool = True) -> str:
        drawn = None
        if self._draw and self._aggregation and run_llm and not self._ending:
            drawn = await self._draw(self.aggregation_string())
        # Nothing is awaited from here until the words are in the context, so a random
        # message is never there without them (they may have been taken meanwhile).
        if self._draw and self._aggregation:
            self._went_with.append(drawn)
            if drawn and drawn.placement == BEFORE:
                self._add_drawn(drawn)
            else:
                self._after = drawn
        return await super()._push_aggregation(run_llm=run_llm)

    async def _run_llm(self) -> None:
        after, self._after = self._after, None
        if after:
            self._add_drawn(after)
        await super()._run_llm()

    async def _on_user_turn_started(self, controller, strategy, params) -> None:
        self._cuts = self._asked and params.enable_interruptions
        await super()._on_user_turn_started(controller, strategy, params)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        if isinstance(frame, SegmentTranscribedFrame):
            # Only for the end of turn; nothing further down has a use for it.
            await self._user_turn_controller.process_frame(frame)
            return
        await super().process_frame(frame, direction)

    def _resumable(self) -> bool:
        messages = self._context.messages
        if not any(m.get("role") == "user" for m in messages):
            return False
        return messages[-1].get("role") in ("user", "assistant")

    async def _maybe_recover_empty_user_turn(
        self, interrupted_bot: bool, *, turn_inference: bool = False
    ) -> bool:
        # ``turn_inference``: the user spoke again after the answer to their words
        # had started, and said nothing more, so that answer is asked for again.
        cut = self._cuts or turn_inference
        resume = cut and not self._user_is_muted and self._resumable()
        if resume and self._consecutive_empty_user_turn_recoveries >= MAX_RESUMES_IN_A_ROW:
            logger.debug(f"{self}: speech without words; the reply stays cut off (too many)")
            resume = False
        logger.debug(
            f"{self}: speech without words; "
            + ("the reply goes on" if resume else "nothing to go on with")
        )
        if self._on_unheard:
            await self._on_unheard(resume)
        if not resume:
            return False
        self._consecutive_empty_user_turn_recoveries += 1
        self._resume()
        if turn_inference:
            await self._run_llm()
        else:
            await self.push_context_frame()
        return True
