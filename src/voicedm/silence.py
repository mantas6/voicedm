"""The silence timer: when the user says nothing for a while after the bot has
spoken, the model is told so and answers as usual.

The message stands for the silence and says nothing else: no instruction what to do
about it, so the character decides. It goes into the conversation as a user message
of its own kind (``storage.SILENCE``), stored like any other message: the model sees
it on later turns and the summary covers it, while the page shows it as a marker and
it never becomes the session's title.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# What the model gets for the user's silence. Tried on a role-play model against "(silence)", "*says
# nothing*" and "(Nothing is said for a while.)": the bare ones were at times taken
# for no cue at all, and the model copied the parenthesis into its spoken reply as a
# stage direction ("(Coldly.) ..."). A bracketed note was answered in character every
# time and never copied.
SILENCE_MESSAGE = "[The user has said nothing for a while.]"
# Silence messages in a row, with nothing from the user in between, after which the
# timer waits for the user to say something: nobody may be listening any more.
MAX_SILENCES_IN_A_ROW = 3


class SilenceTimer(BaseObserver):
    """Counts the user's silence once the bot has finished a reply, and calls
    ``on_silence`` when it reaches ``seconds`` (0: never).

    It counts only while the bot is waiting for the user: a reply has been played to
    its end (its last text has passed the ``output`` transport) and the bot has
    stopped speaking, the user is not speaking, no reply has been asked for since
    (a context frame from the ``user`` aggregator, whatever the turn came from), and
    no summary is being written (``hold``). Anything else stops it, and it starts
    again from nothing when all of that holds again. The bot falls quiet between
    sentences too, whenever speech synthesis is slower than playback; a reply that has
    not reached its end keeps the timer stopped.

    After ``limit`` silence messages in a row it waits until ``user_spoke``.

    Its tasks are started with ``spawn``, so that the call can cancel them as it ends.
    """

    def __init__(
        self,
        seconds: float,
        on_silence: Callable[[], Awaitable[None]],
        *,
        user: FrameProcessor,
        output: FrameProcessor,
        limit: int = MAX_SILENCES_IN_A_ROW,
        spawn: Callable[[Coroutine], asyncio.Task] = asyncio.create_task,
    ) -> None:
        super().__init__()
        self.seconds = seconds
        self.limit = limit
        self._on_silence = on_silence
        self._user = user
        self._output = output
        self._replied = False  # a reply of this call has been played to its end
        self._replying = False  # a reply has been asked for and not played yet
        self._bot_speaking = False
        self._user_speaking = False
        self._held = False
        self._closed = False
        self.silences = 0  # silence messages since the user last said something
        self._spawn = spawn
        self._timer: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._timer is not None

    def _waiting(self) -> bool:
        return (
            self.seconds > 0
            and self._replied
            and not (self._replying or self._bot_speaking or self._user_speaking)
            and not (self._held or self._closed)
            and self.silences < self.limit
        )

    def _update(self) -> None:
        if not self._waiting():
            self._cancel()
        elif self._timer is None:
            self._timer = self._spawn(self._count())

    def _cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    async def _count(self) -> None:
        await asyncio.sleep(self.seconds)
        self._timer = None
        self.silences += 1
        self._replying = True  # until the reply it asks for has been played
        logger.info(
            f"The user said nothing for {self.seconds:g}s; telling the model "
            f"({self.silences} of {self.limit} in a row)"
        )
        if self.silences >= self.limit:
            logger.info("The silence timer now waits for the user to say something")
        try:
            await self._on_silence()
        except Exception:
            logger.exception("Telling the model of the silence failed")

    # -- what the call tells it --

    def set_seconds(self, seconds: float) -> None:
        """A new duration (0: off), counted afresh from now if the timer is running."""
        self.seconds = seconds
        self._cancel()
        self._update()

    def hold(self, on: bool) -> None:
        """Stop the timer while a summary is written (a reply asked for meanwhile would
        wait for it), and let it count again from nothing after."""
        self._held = on
        self._update()

    def user_spoke(self) -> None:
        """The user said or sent something: the silence messages in a row start
        again from none."""
        self.silences = 0
        self._update()

    def reply_requested(self) -> None:
        """A reply is on its way that the context frame may not have shown yet."""
        self._replying = True
        self._update()

    # -- what it sees of the pipeline --

    async def on_push_frame(self, data: FramePushed) -> None:
        frame = data.frame
        if isinstance(frame, LLMFullResponseEndFrame):
            # The reply's end, once the output transport has played all before it.
            if data.source is self._output:
                self._replying = False
                self._replied = True
                self._update()
            return
        if data.direction != FrameDirection.DOWNSTREAM or not data.first_push:
            return
        if isinstance(frame, LLMContextFrame):
            if data.source is self._user:
                self._replying = True
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        elif isinstance(frame, UserStartedSpeakingFrame):
            # Speaking over a reply stops it; what the user says asks for the next.
            self._user_speaking = True
            self._replying = False
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, (EndFrame, CancelFrame)):
            self._closed = True
        else:
            return
        self._update()
