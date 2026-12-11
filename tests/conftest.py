"""Shared test doubles. No real Srota-Turn weights are ever loaded."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOP = 1280


@dataclass
class MockPrediction:
    eot: np.ndarray
    int: np.ndarray


@dataclass
class MockPredictor:
    """Implements SrotaTurn.predict's signature. Returns scripted last-frame values.

    ``eot`` / ``interruption`` may be floats or lists consumed one per call (last value repeats).
    """

    eot: float | list[float] = 0.5
    interruption: float | list[float] = 0.0
    delay_s: float = 0.0
    fail: bool = False
    calls: list[dict] = field(default_factory=list)
    threads: list[str] = field(default_factory=list)

    @staticmethod
    def _next(v: float | list[float]) -> float:
        if isinstance(v, list):
            return v.pop(0) if len(v) > 1 else v[0]
        return v

    def predict(self, ch_a, ch_b=None, sample_rate=16000, window_s=20.0, context_s=10.0):
        self.threads.append(threading.current_thread().name)
        self.calls.append({"ch_a": np.array(ch_a), "ch_b": None if ch_b is None else np.array(ch_b),
                           "sample_rate": sample_rate, "window_s": window_s, "context_s": context_s})
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("boom")
        n = len(ch_a) // HOP
        eot = np.zeros((2, n), dtype=np.float32)
        intr = np.zeros((2, n), dtype=np.float32)
        eot[0, -1] = self._next(self.eot)
        intr[0, -1] = self._next(self.interruption)
        return MockPrediction(eot=eot, int=intr)


def pcm(seconds: float, sample_rate: int = 16000, amp: float = 0.1, freq: float = 220.0) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    x = amp * np.sin(2 * np.pi * freq * t)
    return (x * 32767).astype(np.int16).tobytes()


def silence(seconds: float, sample_rate: int = 16000) -> bytes:
    return np.zeros(int(seconds * sample_rate), dtype=np.int16).tobytes()


def chunks(buf: bytes, sample_rate: int = 16000, chunk_s: float = 0.02):
    step = int(sample_rate * chunk_s) * 2
    for i in range(0, len(buf), step):
        yield buf[i : i + step]


@pytest.fixture
async def setup_ns():
    """Minimal FrameProcessorSetup stand-in for strategies (needs a running loop)."""
    from pipecat.utils.asyncio.task_manager import TaskManager

    return SimpleNamespace(task_manager=TaskManager(), audio_in_sample_rate=16000, audio_out_sample_rate=24000)
