"""Configuration for the Srota-Turn Pipecat analyzer."""

from __future__ import annotations

from pydantic import Field, model_validator

from pipecat.audio.turn.base_turn_analyzer import BaseTurnParams

DEFAULT_MODEL = "Suraj527/srota-turn"
# Best balanced accuracy on TurnBench dev (see the Srota-Turn model card).
DEFAULT_EOT_THRESHOLD = 0.31
DEFAULT_INT_THRESHOLD = 0.22


class SrotaTurnParams(BaseTurnParams):
    """Parameters for :class:`~pipecat_srota_turn.SrotaTurnAnalyzer`.

    Parameters:
        model: Hugging Face repo id or local directory holding ``config.json`` and
            ``model.safetensors``. Ignored when a ``predictor`` is passed to the analyzer.
        device: Torch device ("cpu", "cuda", "mps"...). ``None`` picks CUDA when available.
        amp: bf16 autocast on CUDA (as in evaluation). Ignored on other devices.
        quantize: ``None`` (float32) or ``"int8"``: int8 weights on CPU, about twice as fast per
            step, with slightly different scores (see the model card).
        eot_threshold: The user's turn is COMPLETE when P(end of turn) >= this value.
        int_threshold: Default threshold on P(interruption) used by
            :class:`~pipecat_srota_turn.SrotaTurnInterruptionStrategy`.
        window_s: Seconds of the most recent two-channel audio fed to the model per decision.
            Rounded down to the model's 1.04 s chunk grid so each call is a single window.
        context_s: Warm-up context passed to ``SrotaTurn.predict`` (only matters if the
            snapshot ever spans more than one window).
        stop_secs: Fallback: once the user has been silent this long (after VAD stop), the
            turn is COMPLETE regardless of the model, like smart-turn's ``stop_secs``.
        recheck_secs: While the user stays silent after an INCOMPLETE verdict, re-run the
            model every ``recheck_secs`` of silence (in the background) and end the turn as
            soon as it crosses ``eot_threshold``. ``0`` disables re-checks (smart-turn
            behaviour: one verdict at VAD stop, then the ``stop_secs`` fallback).
        history_secs: Seconds of audio kept in memory per channel (>= ``window_s``).
        streaming: Keep a Srota-Turn stream up to date in the background and score only the newest
            audio at each decision (``SrotaTurn.stream``), instead of re-running the model on the last
            ``window_s`` seconds. Much cheaper per decision; falls back to the window mode if the
            predictor has no ``stream()``.
        stream_lag_secs: Streaming: audio this recent is not committed yet, so agent playback that is
            reported a little late still lands on the right frames. Decisions still score it (peek).
        stream_hop_secs: Streaming: commit new audio to the stream in steps of about this much.
    """

    model: str = DEFAULT_MODEL
    device: str | None = None
    quantize: str | None = None
    amp: bool = True
    eot_threshold: float = Field(default=DEFAULT_EOT_THRESHOLD, ge=0.0, le=1.0)
    int_threshold: float = Field(default=DEFAULT_INT_THRESHOLD, ge=0.0, le=1.0)
    window_s: float = Field(default=20.0, gt=0.0)
    context_s: float = Field(default=10.0, gt=0.0)
    stop_secs: float = Field(default=3.0, gt=0.0)
    recheck_secs: float = Field(default=0.4, ge=0.0)
    history_secs: float = Field(default=24.0, gt=0.0)
    streaming: bool = True
    stream_lag_secs: float = Field(default=0.1, ge=0.0)
    stream_hop_secs: float = Field(default=0.16, gt=0.0)

    @model_validator(mode="after")
    def _check_windows(self) -> "SrotaTurnParams":
        if self.quantize not in (None, "int8"):
            raise ValueError("quantize must be None or 'int8'")
        if self.window_s <= self.context_s:
            raise ValueError("window_s must be longer than context_s")
        if self.history_secs < self.window_s:
            raise ValueError("history_secs must be >= window_s")
        return self
