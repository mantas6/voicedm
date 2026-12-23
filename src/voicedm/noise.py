"""Noise suppression of the caller's audio on the server, with RNNoise.

The call's input transport runs the filter on every chunk of audio before the speech
detection and the speech recogniser see it. Pipecat's ``RNNoiseFilter`` does the work
(through ``pyrnnoise``, which ships RNNoise as a library of its own): it resamples
the 16 kHz call audio to the 48 kHz RNNoise reads and back, in frames of 10 ms.

``NoiseFilter`` adds what a session's setting needs: it can start switched off, and
the setting switches it during a call with Pipecat's ``FilterEnableFrame``, which the
input transport hands to its filter. Switched off, it passes the audio on untouched
and costs nothing.

Pipecat's module logs an error when it is imported without ``pyrnnoise``, so it is
imported only when the filter is made, which only happens where the library is
installed (``Config.noise_filter``).
"""

from __future__ import annotations

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame


class NoiseFilter(BaseAudioFilter):
    """RNNoise on the caller's audio, on or off from the start of the call, and
    switched by a ``FilterEnableFrame`` while it runs."""

    def __init__(self, enabled: bool) -> None:
        from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter

        self._rnnoise = RNNoiseFilter()
        self.enabled = enabled

    async def start(self, sample_rate: int) -> None:
        await self._rnnoise.start(sample_rate)
        # RNNoiseFilter starts on; a filter that starts off tells it so.
        await self._rnnoise.process_frame(FilterEnableFrame(enable=self.enabled))

    async def stop(self) -> None:
        await self._rnnoise.stop()

    async def process_frame(self, frame: FilterControlFrame) -> None:
        if isinstance(frame, FilterEnableFrame):
            self.enabled = frame.enable
        await self._rnnoise.process_frame(frame)

    async def filter(self, audio: bytes) -> bytes:
        return await self._rnnoise.filter(audio)
