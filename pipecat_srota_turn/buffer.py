"""Two-channel (user + agent) rolling audio buffer on one shared 16 kHz timeline.

The user channel is the clock: every user sample advances "now". Agent audio is
scheduled like a playback queue: a chunk starts at ``max(end of previous agent
audio, now - chunk length)``. Agent audio that arrives in real time (tapped after
the output transport, which paces playback) covers the span that just elapsed;
audio that arrives in a burst
(tapped before the output transport) is queued into the future and plays out
as the user clock advances. On an interruption the unplayed future is dropped.
"""

from __future__ import annotations

import numpy as np

MODEL_SAMPLE_RATE = 16_000
HOP = 1280  # one Srota-Turn frame = 80 ms at 16 kHz
ALIGN_FRAMES = 13  # encoder causal chunk (1.04 s); window lengths are multiples of this
FPS = MODEL_SAMPLE_RATE / HOP  # 12.5
MAX_BACKDATE = MODEL_SAMPLE_RATE // 10  # real-time output frames are 10-40 ms; never backdate > 100 ms


def model_window_samples(window_s: float) -> int:
    """Largest snapshot (in 16 kHz samples) that ``SrotaTurn.predict`` runs as ONE window.

    Mirrors ``srota_turn.inference._to_frames(window_s, 12.5, 13, "round")`` so a snapshot
    never spills into a second (wasted) window.
    """
    chunks = max(1, round(window_s * FPS / ALIGN_FRAMES))
    return chunks * ALIGN_FRAMES * HOP


def pcm16_to_float(buffer: bytes, num_channels: int = 1) -> np.ndarray:
    """int16 PCM bytes -> mono float32 in [-1, 1] (multi-channel audio is averaged)."""
    pcm = np.frombuffer(buffer, dtype=np.int16).astype(np.float32) / 32768.0
    if num_channels > 1:
        usable = len(pcm) - len(pcm) % num_channels
        pcm = pcm[:usable].reshape(-1, num_channels).mean(axis=1)
    return pcm


class StreamResampler:
    """Streaming mono float32 resampler to 16 kHz (soxr), identity when rates match."""

    def __init__(self, in_rate: int, out_rate: int = MODEL_SAMPLE_RATE) -> None:
        if in_rate <= 0 or out_rate <= 0:
            raise ValueError(f"sample rates must be positive, got {in_rate} -> {out_rate}")
        self.in_rate = in_rate
        self.out_rate = out_rate
        self._stream = None
        if in_rate != out_rate:
            import soxr

            self._stream = soxr.ResampleStream(in_rate, out_rate, 1, dtype="float32", quality="HQ")

    def process(self, x: np.ndarray) -> np.ndarray:
        if self._stream is None:
            return np.asarray(x, dtype=np.float32)
        return np.asarray(self._stream.resample_chunk(np.asarray(x, dtype=np.float32)), dtype=np.float32)


class DualChannelBuffer:
    """Rolling user/agent audio aligned on the user's sample clock.

    Positions are absolute sample indices since the buffer was created. Memory is a
    preallocated array per channel; old audio beyond ``history_samples`` is dropped.
    """

    def __init__(self, history_samples: int, max_agent_lead_samples: int | None = None,
                 max_backdate_samples: int = MAX_BACKDATE) -> None:
        if history_samples <= 0:
            raise ValueError("history_samples must be positive")
        self.history = int(history_samples)
        self.max_lead = int(max_agent_lead_samples if max_agent_lead_samples is not None else history_samples)
        self.max_backdate = max(0, int(max_backdate_samples))
        self._alloc = 2 * self.history + self.max_lead
        self._user = np.zeros(self._alloc, dtype=np.float32)
        self._agent = np.zeros(self._alloc, dtype=np.float32)
        self._start = 0  # absolute index of array position 0
        self._user_end = 0  # absolute index one past the last user sample ("now")
        self._agent_end = 0  # absolute index one past the last scheduled agent sample

    @property
    def now(self) -> int:
        """Absolute user-clock position in samples."""
        return self._user_end

    @property
    def agent_end(self) -> int:
        return self._agent_end

    @property
    def available(self) -> int:
        """User samples currently held."""
        return self._user_end - self._start

    def _compact(self, needed_end: int) -> None:
        """Shift data left so that absolute ``needed_end`` fits in the arrays."""
        if needed_end - self._start <= self._alloc:
            return
        new_start = max(self._start, self._user_end - self.history)
        shift = new_start - self._start
        if shift <= 0:
            return
        keep = self._alloc - shift
        for arr in (self._user, self._agent):
            arr[:keep] = arr[shift:]
            arr[keep:] = 0.0
        self._start = new_start

    def append_user(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32)
        if len(x) == 0:
            return
        if len(x) > self.history:  # only the most recent history is ever needed: restart arrays
            self._user_end += len(x) - self.history
            self._user[:] = 0.0
            self._agent[:] = 0.0
            self._start = self._agent_end = self._user_end
            x = x[-self.history :]
        end = self._user_end + len(x)
        self._compact(end)
        a = self._user_end - self._start
        self._user[a : a + len(x)] = x
        self._user_end = end

    def append_agent(self, x: np.ndarray) -> None:
        """Schedule agent audio right after previously scheduled audio.

        A chunk is placed at ``max(previous agent end, now - min(len(chunk), 100 ms))``: real-time
        chunks (tapped after the output transport) cover the span that just elapsed;
        bursts queue into the future.
        """
        x = np.asarray(x, dtype=np.float32)
        if len(x) == 0:
            return
        # A chunk that arrives in real time was just played: it covers [now - len, now).
        backdate = min(len(x), self.max_backdate)
        pos = max(self._agent_end, self._user_end - backdate, self._start)
        max_end = self._user_end + self.max_lead
        if pos >= max_end:
            return  # absurdly far ahead of playback: drop
        x = x[: max_end - pos]
        self._compact(pos + len(x))
        a = pos - self._start
        self._agent[a : a + len(x)] = x
        self._agent_end = pos + len(x)

    def drop_unplayed_agent(self) -> None:
        """Interruption: discard agent audio scheduled after "now"."""
        if self._agent_end > self._user_end:
            a = self._user_end - self._start
            b = self._agent_end - self._start
            self._agent[a:b] = 0.0
            self._agent_end = self._user_end

    def snapshot(self, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """Copies of the last ``n_samples`` (at most) of both channels, ending at "now"."""
        n = max(0, min(int(n_samples), self.available))
        b = self._user_end - self._start
        a = b - n
        return self._user[a:b].copy(), self._agent[a:b].copy()

    def read(self, start: int, end: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Copies of both channels over absolute samples [start, end), or None if `start` was dropped."""
        if start < self._start or end > self._user_end or end < start:
            return None
        a, b = start - self._start, end - self._start
        return self._user[a:b].copy(), self._agent[a:b].copy()

    def reset(self) -> None:
        self._user[:] = 0.0
        self._agent[:] = 0.0
        self._start = self._user_end = self._agent_end = 0
