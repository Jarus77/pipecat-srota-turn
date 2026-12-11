"""Pipecat turn analyzer backed by the Srota-Turn two-channel turn-taking model."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from loguru import logger

from pipecat.audio.turn.base_turn_analyzer import BaseTurnAnalyzer, EndOfTurnState
from pipecat.metrics.metrics import MetricsData, TurnMetricsData

from pipecat_srota_turn.buffer import (
    HOP,
    MODEL_SAMPLE_RATE,
    DualChannelBuffer,
    StreamResampler,
    model_window_samples,
    pcm16_to_float,
)
from pipecat_srota_turn.params import SrotaTurnParams

DEFAULT_INPUT_SAMPLE_RATE = 16_000
MAX_QUEUED_COMMITS = 2


class TurnPredictor(Protocol):
    """Anything with ``SrotaTurn.predict``'s signature (the real model, or a test double).

    Must return an object with ``eot`` and ``int`` arrays shaped ``[2, T]``
    (row 0 = channel A = user, row 1 = agent).
    """

    def predict(self, ch_a: np.ndarray, ch_b: np.ndarray | None = None, sample_rate: int = 16000,
                window_s: float = 20.0, context_s: float = 10.0) -> Any: ...


@dataclass(frozen=True)
class SrotaTurnResult:
    """Model reading at the most recent frame.

    Parameters:
        eot: P(the user's turn is ending) at the last frame.
        interruption: P(the user is really taking the floor) at the last frame.
        agent_eot: P(the agent's turn is ending) at the last frame.
        inference_ms: Wall time of the model call.
        audio_secs: Seconds of audio the model saw.
    """

    eot: float
    interruption: float
    agent_eot: float
    inference_ms: float
    audio_secs: float


class _LiveStream:
    """A Srota-Turn stream and its position on the buffer's sample clock.

    ``cursor`` (absolute sample index of the first audio not yet committed) is only touched on the event
    loop; the stream itself and ``last`` only in the single model worker thread, in submission order.
    """

    def __init__(self, stream: Any, cursor: int) -> None:
        self.stream = stream
        self.cursor = cursor
        self.last: tuple[np.ndarray, np.ndarray, float] | None = None  # eot[2], int[2], end time (s)
        self.failed = False


def load_srota_turn(params: SrotaTurnParams) -> TurnPredictor:
    """Load the real Srota-Turn model (``pip install srota-turn``)."""
    try:
        from srota_turn import SrotaTurn
    except ImportError as e:  # pragma: no cover - exercised only without the dependency
        raise ImportError(
            "SrotaTurnAnalyzer needs the `srota-turn` package: "
            "GIT_LFS_SKIP_SMUDGE=1 pip install git+https://huggingface.co/Suraj527/srota-turn"
        ) from e
    logger.debug(f"Loading Srota-Turn from {params.model} (device={params.device or 'auto'})...")
    extra = {"quantize": params.quantize} if params.quantize else {}
    model = SrotaTurn.from_pretrained(params.model, device=params.device, amp=params.amp, **extra)
    logger.debug("Loaded Srota-Turn")
    return model


class SrotaTurnAnalyzer(BaseTurnAnalyzer):
    """End-of-turn analyzer using Srota-Turn on the user + agent audio.

    Streaming (default): a Srota-Turn stream follows the call in the background, committing audio every
    ``stream_hop_secs``; a decision only scores the newest, not-yet-committed audio. Window mode
    (``streaming=False``, or a predictor without ``stream()``): each decision re-runs the model on the
    last ``window_s`` seconds.

    Use it like ``LocalSmartTurnAnalyzerV3``: pass it to
    ``TurnAnalyzerUserTurnStopStrategy(turn_analyzer=...)``. Feed the bot's audio with
    :class:`~pipecat_srota_turn.SrotaTurnAgentAudioTap` for best accuracy; without it the
    agent channel is silence.

    Behaviour per user turn:
      * VAD stop -> ``analyze_end_of_turn`` runs the model off the event loop and returns
        COMPLETE when P(eot) >= ``eot_threshold``.
      * While still silent after an INCOMPLETE verdict, the model is re-run in the
        background every ``recheck_secs``; ``append_audio`` returns COMPLETE once it crosses.
      * ``stop_secs`` of silence ends the turn regardless (fallback).

    Unlike smart-turn, audio history is kept across turns (the model is conversational).
    """

    def __init__(self, *, sample_rate: int | None = None, params: SrotaTurnParams | None = None,
                 predictor: TurnPredictor | None = None) -> None:
        """Initialize the analyzer.

        Args:
            sample_rate: Fixed input sample rate. Normally left unset: the stop strategy sets
                it from the pipeline's ``audio_in_sample_rate``.
            params: Analyzer configuration.
            predictor: Object with ``SrotaTurn.predict``'s interface. Defaults to loading
                ``SrotaTurn.from_pretrained(params.model)`` now (so the first turn is fast).
        """
        super().__init__(sample_rate=sample_rate)
        self._params = params or SrotaTurnParams()
        self._predictor = predictor if predictor is not None else load_srota_turn(self._params)
        self._snapshot_samples = model_window_samples(self._params.window_s)
        history = max(int(self._params.history_secs * MODEL_SAMPLE_RATE), self._snapshot_samples)
        self._buffer = DualChannelBuffer(history_samples=history)
        self._user_resampler: StreamResampler | None = None
        self._agent_resampler: StreamResampler | None = None
        self._last_user_buffer: bytes | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._last_result: SrotaTurnResult | None = None
        self._use_stream = self._params.streaming and callable(getattr(self._predictor, "stream", None))
        self._live: _LiveStream | None = None
        self._commits: list[Future] = []  # queued stream updates (bounded: see MAX_QUEUED_COMMITS)
        self._reset_turn()

    # ------------------------------------------------------------------ BaseTurnAnalyzer API

    @property
    def speech_triggered(self) -> bool:
        """Whether the user has spoken in the current (unfinished) turn."""
        return self._speech_triggered

    @property
    def params(self) -> SrotaTurnParams:
        """The analyzer's parameters."""
        return self._params

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        """Buffer one input audio chunk and track speech/silence for the fallback timer.

        Args:
            buffer: int16 mono PCM at the pipeline input sample rate.
            is_speech: Whether VAD says the user is speaking.

        Returns:
            COMPLETE on the ``stop_secs`` fallback or a background re-check crossing the
            threshold; INCOMPLETE otherwise.
        """
        n_samples = self.ingest_user_audio(buffer)
        if is_speech:
            self._silence_ms = 0.0
            self._speech_triggered = True
            self._verdict_pending = False  # the user resumed: any earlier verdict is stale
            self._recheck = None
            return EndOfTurnState.INCOMPLETE
        if not self._speech_triggered:
            return EndOfTurnState.INCOMPLETE

        self._silence_ms += 1000.0 * n_samples / self._input_rate
        if self._silence_ms >= self._params.stop_secs * 1000.0:
            logger.debug(f"Srota-Turn: end of turn by stop_secs fallback ({self._silence_ms:.0f} ms silence)")
            self._reset_turn()
            self._completed = (EndOfTurnState.COMPLETE, None)
            return EndOfTurnState.COMPLETE
        return self._poll_recheck()

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        """Run Srota-Turn on the latest audio (in a worker thread) and threshold P(eot)."""
        if self._completed is not None:  # already decided inside append_audio
            state, metrics = self._completed
            self._completed = None
            return state, metrics
        try:
            result = await self.predict_latest()
        except Exception as e:  # the stop_secs fallback still ends the turn
            logger.warning(f"Srota-Turn inference failed, waiting for stop_secs fallback: {e}")
            self._mark_checked()
            return EndOfTurnState.INCOMPLETE, None
        if result is None:
            self._mark_checked()
            return EndOfTurnState.INCOMPLETE, None
        complete = result.eot >= self._params.eot_threshold
        logger.debug(f"Srota-Turn: P(eot)={result.eot:.3f} -> {'COMPLETE' if complete else 'INCOMPLETE'}")
        if complete:
            self._reset_turn()
        else:
            self._mark_checked()
        return (EndOfTurnState.COMPLETE if complete else EndOfTurnState.INCOMPLETE), self._metrics(result, complete)

    def clear(self) -> None:
        """Reset per-turn state. Audio history is kept for context."""
        self._reset_turn()

    async def cleanup(self) -> None:
        """Release the worker thread (re-created on demand, as Pipecat may re-apply strategies)."""
        try:
            await super().cleanup()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

    # ------------------------------------------------------------------ audio inputs

    @property
    def _input_rate(self) -> int:
        return self._sample_rate or self._init_sample_rate or DEFAULT_INPUT_SAMPLE_RATE

    def ingest_user_audio(self, buffer: bytes, sample_rate: int | None = None) -> int:
        """Add user audio to the timeline once (a repeat of the same ``bytes`` object is ignored).

        Both the stop strategy (via ``append_audio``) and the interruption strategy see the
        same ``InputAudioRawFrame``; identity de-duplication lets either one feed the buffer.

        Returns:
            Number of input samples in ``buffer``.
        """
        n_samples = len(buffer) // 2
        if buffer is self._last_user_buffer:
            return n_samples
        self._last_user_buffer = buffer
        rate = sample_rate or self._input_rate
        if self._user_resampler is None or self._user_resampler.in_rate != rate:
            self._user_resampler = StreamResampler(rate)
        self._buffer.append_user(self._user_resampler.process(pcm16_to_float(buffer)))
        self._advance_stream()
        return n_samples

    def append_agent_audio(self, audio: bytes, sample_rate: int, num_channels: int = 1) -> None:
        """Add bot playback audio (int16 PCM) to the agent channel, aligned to the user clock."""
        if self._agent_resampler is None or self._agent_resampler.in_rate != sample_rate:
            self._agent_resampler = StreamResampler(sample_rate)
        self._buffer.append_agent(self._agent_resampler.process(pcm16_to_float(audio, num_channels)))

    def drop_unplayed_agent_audio(self) -> None:
        """Bot was interrupted: forget agent audio queued for the future."""
        self._buffer.drop_unplayed_agent()

    def reset_audio(self) -> None:
        """Forget all buffered audio (e.g. a new call on a reused analyzer)."""
        self._buffer.reset()
        self._user_resampler = self._agent_resampler = None
        self._last_user_buffer = None
        self._live = None
        self._commits = []
        self._reset_turn()

    @property
    def audio_buffer(self) -> DualChannelBuffer:
        """The aligned two-channel buffer (read-only use)."""
        return self._buffer

    @property
    def last_result(self) -> SrotaTurnResult | None:
        """Most recent model reading (eot / interruption probabilities)."""
        return self._last_result

    # ------------------------------------------------------------------ inference

    @property
    def _model_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="srota-turn")
        return self._executor

    def _snapshot(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Latest audio, trimmed to whole 80 ms frames from the START so the last frame ends now."""
        user, agent = self._buffer.snapshot(self._snapshot_samples)
        n = (len(user) // HOP) * HOP
        if n == 0:
            return None
        return user[-n:], agent[-n:]

    def _run_model(self, user: np.ndarray, agent: np.ndarray) -> SrotaTurnResult:
        """Blocking model call; runs in the worker thread."""
        t0 = time.perf_counter()
        pred = self._predictor.predict(user, agent, sample_rate=MODEL_SAMPLE_RATE,
                                       window_s=self._params.window_s, context_s=self._params.context_s)
        eot = np.asarray(pred.eot)
        intr = np.asarray(pred.int)
        result = SrotaTurnResult(
            eot=float(eot[0, -1]), interruption=float(intr[0, -1]), agent_eot=float(eot[1, -1]),
            inference_ms=(time.perf_counter() - t0) * 1000.0, audio_secs=len(user) / MODEL_SAMPLE_RATE)
        self._last_result = result
        return result

    def submit_prediction(self) -> Future | None:
        """Start a model run on the latest audio in the worker thread (non-blocking)."""
        if self._use_stream:
            live, span = self._read_uncommitted((self._buffer.now // HOP) * HOP)
            return self._model_executor.submit(self._peek, live, *span)
        snap = self._snapshot()
        if snap is None:
            return None
        return self._model_executor.submit(self._run_model, *snap)

    async def predict_latest(self) -> SrotaTurnResult | None:
        """Run the model on the latest audio without blocking the event loop."""
        fut = self.submit_prediction()
        if fut is None:
            return None
        return await asyncio.wrap_future(fut)

    # ------------------------------------------------------------------ streaming

    def _live_stream(self) -> _LiveStream:
        if self._live is None or self._live.failed:
            start = self._buffer.now - self._buffer.available
            cursor = -(-start // HOP) * HOP  # first frame boundary still in the buffer
            stream = self._predictor.stream(window_s=self._params.window_s, context_s=self._params.context_s)
            self._live = _LiveStream(stream, cursor)
        return self._live

    def _read_uncommitted(self, end: int) -> tuple[_LiveStream, tuple[np.ndarray, np.ndarray]]:
        """Audio from the stream's cursor to `end`; restarts the stream if that audio was already dropped."""
        live = self._live_stream()
        span = self._buffer.read(live.cursor, max(end, live.cursor))
        if span is None:
            logger.warning("Srota-Turn: stream fell behind the audio history; restarting it")
            self._live = None
            live = self._live_stream()
            span = self._buffer.read(live.cursor, max(end, live.cursor))
        return live, span

    def _advance_stream(self) -> None:
        """Commit settled audio (older than ``stream_lag_secs``) to the stream, one batch at a time."""
        if not self._use_stream:
            return
        self._commits = [f for f in self._commits if not f.done()]
        if len(self._commits) >= MAX_QUEUED_COMMITS:  # worker is behind: let audio batch up instead
            return
        lag = int(self._params.stream_lag_secs * MODEL_SAMPLE_RATE)
        hop = max(1, round(self._params.stream_hop_secs * MODEL_SAMPLE_RATE / HOP)) * HOP
        target = ((self._buffer.now - lag) // HOP) * HOP
        live = self._live_stream()
        if target - live.cursor < hop:
            return
        live, span = self._read_uncommitted(target)
        if len(span[0]) == 0:
            return
        self._commits.append(self._model_executor.submit(self._commit, live, *span))
        live.cursor += len(span[0])

    @staticmethod
    def _commit(live: _LiveStream, user: np.ndarray, agent: np.ndarray) -> None:
        """Worker thread: push settled audio. A failure discards the stream (a new one takes over)."""
        if live.failed:
            return
        try:
            out = live.stream.push(user, agent)
        except Exception as e:
            live.failed = True
            logger.warning(f"Srota-Turn: stream update failed, restarting the stream: {e}")
            return
        if np.asarray(out.eot).shape[1]:
            live.last = (np.asarray(out.eot)[:, -1], np.asarray(out.int)[:, -1], float(out.times[-1]))

    def _peek(self, live: _LiveStream, user: np.ndarray, agent: np.ndarray) -> SrotaTurnResult | None:
        """Worker thread: score the uncommitted audio on top of the stream, without committing it."""
        t0 = time.perf_counter()
        try:
            out = live.stream.peek(user, agent) if len(user) else None
        except Exception:
            live.failed = True
            raise
        if out is not None and np.asarray(out.eot).shape[1]:
            eot, intr, end_s = np.asarray(out.eot)[:, -1], np.asarray(out.int)[:, -1], float(out.times[-1])
        elif live.last is not None:
            eot, intr, end_s = live.last
        else:
            return None
        result = SrotaTurnResult(eot=float(eot[0]), interruption=float(intr[0]), agent_eot=float(eot[1]),
                                 inference_ms=(time.perf_counter() - t0) * 1000.0, audio_secs=end_s)
        self._last_result = result
        return result

    # ------------------------------------------------------------------ turn state

    def _reset_turn(self) -> None:
        self._speech_triggered = False
        self._silence_ms = 0.0
        self._verdict_pending = False  # an INCOMPLETE verdict was given; re-checks are allowed
        self._last_check_ms = 0.0
        self._recheck: Future | None = None
        self._completed: tuple[EndOfTurnState, MetricsData | None] | None = None

    def _mark_checked(self) -> None:
        self._verdict_pending = True
        self._last_check_ms = self._silence_ms

    def _poll_recheck(self) -> EndOfTurnState:
        """Background re-checks during silence after an INCOMPLETE verdict."""
        if not self._verdict_pending or self._params.recheck_secs <= 0:
            return EndOfTurnState.INCOMPLETE
        fut = self._recheck
        if fut is not None and fut.done():
            self._recheck = None
            try:
                result = fut.result()
            except Exception as e:
                logger.warning(f"Srota-Turn re-check failed: {e}")
                return EndOfTurnState.INCOMPLETE
            if result.eot >= self._params.eot_threshold:
                logger.debug(f"Srota-Turn: re-check P(eot)={result.eot:.3f} -> COMPLETE")
                self._reset_turn()
                self._completed = (EndOfTurnState.COMPLETE, self._metrics(result, True))
                return EndOfTurnState.COMPLETE
        elif fut is None and self._silence_ms - self._last_check_ms >= self._params.recheck_secs * 1000.0:
            self._last_check_ms = self._silence_ms
            self._recheck = self.submit_prediction()
        return EndOfTurnState.INCOMPLETE

    def _metrics(self, result: SrotaTurnResult, complete: bool) -> TurnMetricsData:
        return TurnMetricsData(processor="SrotaTurnAnalyzer", is_complete=complete,
                               probability=result.eot, e2e_processing_time_ms=result.inference_ms)
