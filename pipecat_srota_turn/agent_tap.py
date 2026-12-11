"""Frame processor that feeds the bot's own audio into the Srota-Turn agent channel."""

from __future__ import annotations

from pipecat.frames.frames import Frame, InterruptionFrame, OutputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from pipecat_srota_turn.analyzer import SrotaTurnAnalyzer


class SrotaTurnAgentAudioTap(FrameProcessor):
    """Pass-through processor that copies bot audio into a :class:`SrotaTurnAnalyzer`.

    Recommended placement: right AFTER ``transport.output()``. The output transport pushes
    each ``OutputAudioRawFrame`` downstream only once it has been written to the
    transport, at playback pace, and audio cancelled by an interruption never reaches it,
    so the agent channel matches what the user actually heard.

    Placing it before ``transport.output()`` (e.g. right after TTS) also works: TTS audio
    arriving faster than real time is queued on the analyzer's timeline and played out
    against the user clock, and an ``InterruptionFrame`` drops the unplayed remainder.
    It is less exact (transport buffering/jitter is not modelled).
    """

    def __init__(self, analyzer: SrotaTurnAnalyzer, **kwargs) -> None:
        """Initialize the tap.

        Args:
            analyzer: The analyzer whose agent channel receives the bot audio.
            **kwargs: Passed to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._analyzer = analyzer

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Copy downstream bot audio into the analyzer, then forward every frame unchanged."""
        await super().process_frame(frame, direction)
        if isinstance(frame, OutputAudioRawFrame) and direction == FrameDirection.DOWNSTREAM:
            if frame.audio:
                self._analyzer.append_agent_audio(frame.audio, frame.sample_rate, frame.num_channels)
        elif isinstance(frame, InterruptionFrame):
            self._analyzer.drop_unplayed_agent_audio()
        await self.push_frame(frame, direction)
