"""User turn start strategy: Srota-Turn's interruption head decides barge-in vs backchannel."""

from __future__ import annotations

import asyncio

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy

from pipecat_srota_turn.analyzer import SrotaTurnAnalyzer, SrotaTurnResult


class SrotaTurnInterruptionStrategy(BaseUserTurnStartStrategy):
    """Start a user turn (and interrupt the bot) only for real barge-ins.

    * Bot silent: a user turn starts as soon as VAD detects speech (nothing to filter).
    * Bot speaking: after ``min_speech_secs`` of user speech the model is run every
      ``check_interval_secs`` in a background task; when P(interruption) >= threshold the
      turn starts. Speech that ends (VAD stop) without crossing it is treated as a
      backchannel ("mm-hm", "yeah"): no turn, the bot keeps talking, and its transcript is
      dropped from the aggregation.
    * User still speaking after ``max_decision_secs``, or the bot stops while the user is
      speaking: the turn starts anyway.

    Use it instead of ``VADUserTurnStartStrategy`` / ``TranscriptionUserTurnStartStrategy``
    (in the default ``StrategyMode.FIRST`` those would start the turn on any speech).
    Share the same analyzer as the stop strategy so the model and buffers are reused.
    """

    def __init__(self, *, analyzer: SrotaTurnAnalyzer, int_threshold: float | None = None,
                 min_speech_secs: float = 0.24, check_interval_secs: float = 0.16,
                 max_decision_secs: float = 1.5, **kwargs) -> None:
        """Initialize the strategy.

        Args:
            analyzer: Shared :class:`SrotaTurnAnalyzer` (model + aligned audio buffers).
            int_threshold: P(interruption) threshold. Defaults to ``analyzer.params.int_threshold``.
            min_speech_secs: User speech required before the first check.
            check_interval_secs: Speech between checks while undecided.
            max_decision_secs: Speech after which the turn starts without a model decision.
            **kwargs: Passed to ``BaseUserTurnStartStrategy``.
        """
        super().__init__(**kwargs)
        if min_speech_secs < 0 or check_interval_secs <= 0 or max_decision_secs <= 0:
            raise ValueError("min_speech_secs must be >= 0; check_interval_secs, max_decision_secs > 0")
        self._analyzer = analyzer
        self._threshold = analyzer.params.int_threshold if int_threshold is None else float(int_threshold)
        if not 0.0 <= self._threshold <= 1.0:
            raise ValueError("int_threshold must be in [0, 1]")
        self._min_speech_ms = min_speech_secs * 1000.0
        self._interval_ms = check_interval_secs * 1000.0
        self._max_ms = max_decision_secs * 1000.0
        self._bot_speaking = False
        self._check_task: asyncio.Task | None = None
        self._backchannel_pending = False
        self._reset_candidate()

    @property
    def int_threshold(self) -> float:
        """The P(interruption) threshold in use."""
        return self._threshold

    def _reset_candidate(self) -> None:
        self._speech_active = False
        self._decision_made = False
        self._speech_ms = 0.0
        self._last_check_ms = -1.0e9
        self._candidate_id = getattr(self, "_candidate_id", 0) + 1  # invalidates in-flight checks

    async def handle_user_turn_started(self) -> None:
        """A turn started (by us or another strategy): stop deciding for this utterance."""
        await super().handle_user_turn_started()
        self._decision_made = True
        self._backchannel_pending = False

    async def cleanup(self) -> None:
        """Cancel an in-flight check."""
        await super().cleanup()
        await self._cancel_check()

    async def process_frame(self, frame: Frame) -> None:
        """Track bot/user speech and decide whether user speech is an interruption."""
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self._speech_active and not self._decision_made:
                await self._start_turn("bot stopped while user speaking")
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            await self._cancel_check()
            self._reset_candidate()
            self._speech_active = True
            self._backchannel_pending = False
            if not self._bot_speaking:
                await self._start_turn("user spoke while bot silent")
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            if self._speech_active and not self._decision_made:
                logger.debug(f"{self}: speech ended below P(int) threshold -> backchannel")
                self._backchannel_pending = True
            await self._cancel_check()
            self._reset_candidate()
        elif isinstance(frame, InputAudioRawFrame):
            await self._handle_audio(frame)
        elif isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)):
            if self._backchannel_pending and not self._speech_active:
                await self.trigger_reset_aggregation()  # don't let "mm-hm" leak into the next turn

    async def _handle_audio(self, frame: InputAudioRawFrame) -> None:
        n_samples = self._analyzer.ingest_user_audio(frame.audio, frame.sample_rate)
        if not (self._speech_active and not self._decision_made and self._bot_speaking):
            return
        self._speech_ms += 1000.0 * n_samples / frame.sample_rate
        if self._speech_ms >= self._max_ms:
            await self._start_turn(f"user kept speaking for {self._speech_ms:.0f} ms")
            return
        due = (self._speech_ms >= self._min_speech_ms
               and self._speech_ms - self._last_check_ms >= self._interval_ms)
        if due and self._check_task is None:
            self._last_check_ms = self._speech_ms
            self._check_task = self.create_task(self._check(self._candidate_id), "srota_turn_int_check")

    async def _check(self, candidate_id: int) -> None:
        try:
            result: SrotaTurnResult | None = await self._analyzer.predict_latest()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"{self}: Srota-Turn interruption check failed: {e}")
            return
        finally:
            self._check_task = None
        if result is None or candidate_id != self._candidate_id or self._decision_made:
            return
        if result.interruption >= self._threshold:
            await self._start_turn(f"P(int)={result.interruption:.3f} >= {self._threshold}")
        else:
            logger.trace(f"{self}: P(int)={result.interruption:.3f} < {self._threshold}, waiting")

    async def _start_turn(self, reason: str) -> None:
        self._decision_made = True
        logger.debug(f"{self}: user turn started ({reason})")
        await self.report_user_turn_started()

    async def _cancel_check(self) -> None:
        task, self._check_task = self._check_task, None
        if task is not None and task is not asyncio.current_task():
            await self.cancel_task(task)
