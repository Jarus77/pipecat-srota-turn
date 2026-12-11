"""Streaming mode: the analyzer keeps a Srota-Turn stream up to date in the background and each decision
scores only the newest audio (``peek``), instead of re-running the model on the last ~20 s."""

import asyncio
import json
import threading
from dataclasses import dataclass, field

import numpy as np
import pytest

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState

from conftest import MockPredictor, chunks, pcm, silence
from pipecat_srota_turn import SrotaTurnAnalyzer, SrotaTurnParams

SR = 16000
HOP = 1280


@dataclass
class _Pred:
    eot: np.ndarray
    int: np.ndarray
    times: np.ndarray


@dataclass
class MockStream:
    """Records what the analyzer feeds; returns ``eot_value`` on every frame."""

    eot_value: float = 0.5
    pushes: list = field(default_factory=list)
    peeks: list = field(default_factory=list)
    threads: list = field(default_factory=list)
    frames: int = 0

    def _out(self, user, t0):
        n = len(user) // HOP
        eot = np.full((2, n), self.eot_value, np.float32)
        return _Pred(eot=eot, int=np.zeros((2, n), np.float32), times=(np.arange(t0 + 1, t0 + n + 1) / 12.5))

    def push(self, user, agent=None, silence_agent=False):
        self.threads.append(threading.current_thread().name)
        assert len(user) % HOP == 0 and len(agent) == len(user)
        self.pushes.append((np.array(user), np.array(agent)))
        out = self._out(user, self.frames)
        self.frames += len(user) // HOP
        return out

    def peek(self, user, agent=None, silence_agent=False):
        self.threads.append(threading.current_thread().name)
        assert len(user) % HOP == 0 and len(agent) == len(user)
        self.peeks.append((np.array(user), np.array(agent)))
        return self._out(user, self.frames)


@dataclass
class StreamingPredictor(MockPredictor):
    streams: list = field(default_factory=list)
    eot_value: float = 0.5

    def stream(self, sample_rate=16000, window_s=20.0, context_s=10.0):
        self.stream_kwargs = {"window_s": window_s, "context_s": context_s}
        s = MockStream(eot_value=self.eot_value)
        self.streams.append(s)
        return s


def make(predictor, **params):
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(**params), predictor=predictor)
    a.set_sample_rate(SR)
    return a


def feed(a, buf, is_speech):
    return [a.append_audio(c, is_speech) for c in chunks(buf, SR)]


async def settle(a):
    """Wait until queued background commits have run."""
    await asyncio.wrap_future(a._model_executor.submit(lambda: None))


async def feed_live(a, buf, is_speech):
    """Feed as a live call would: the model worker gets to run between 20 ms chunks."""
    for i, c in enumerate(chunks(buf, SR)):
        a.append_audio(c, is_speech)
        if i % 4 == 3:
            await settle(a)


def test_params_streaming_defaults():
    p = SrotaTurnParams()
    assert p.streaming is True
    assert p.stream_lag_secs == pytest.approx(0.1)
    assert p.stream_hop_secs == pytest.approx(0.16)
    with pytest.raises(ValueError):
        SrotaTurnParams(stream_hop_secs=0.0)
    with pytest.raises(ValueError):
        SrotaTurnParams(stream_lag_secs=-0.1)


async def test_background_commits_follow_the_audio_without_any_decision():
    pred = StreamingPredictor()
    a = make(pred)
    await feed_live(a, pcm(3.0), True)
    await settle(a)
    s = pred.streams[0]
    committed = sum(len(u) for u, _ in s.pushes)
    lag = 0.1 * SR
    assert 3.0 * SR - lag - 0.16 * SR - HOP <= committed <= 3.0 * SR - lag
    assert all(len(u) <= 4 * HOP for u, _ in s.pushes[1:])  # small, frequent pushes
    assert not pred.calls  # the window predict is never used
    assert pred.stream_kwargs == {"window_s": 20.0, "context_s": 10.0}  # same windows as predict
    assert s.threads and all(t.startswith("srota-turn") for t in s.threads)  # off the event loop
    await a.cleanup()


async def test_committed_audio_is_the_buffered_audio_in_order():
    pred = StreamingPredictor()
    a = make(pred)
    speech = pcm(2.0)
    feed(a, speech, True)
    await settle(a)
    got = np.concatenate([u for u, _ in pred.streams[0].pushes])
    want = np.frombuffer(speech, dtype=np.int16).astype(np.float32) / 32768.0
    np.testing.assert_allclose(got, want[: len(got)], atol=1e-6)
    await a.cleanup()


async def test_decision_scores_only_the_newest_audio():
    pred = StreamingPredictor(eot_value=0.9)
    a = make(pred)
    await feed_live(a, pcm(2.0), True)
    await feed_live(a, silence(0.2), False)
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE and metrics.probability == pytest.approx(0.9)
    s = pred.streams[0]
    assert len(s.peeks) == 1
    peeked = len(s.peeks[0][0])
    assert 0 < peeked <= 0.1 * SR + 0.16 * SR + HOP  # lag + at most one hop of not-yet-committed audio
    total = sum(len(u) for u, _ in s.pushes) + peeked
    assert total == (int(2.2 * SR) // HOP) * HOP  # committed + peeked = every whole frame up to now
    assert a.last_result.audio_secs == pytest.approx(total / SR)
    await a.cleanup()


async def test_agent_audio_reaches_the_stream_on_channel_b():
    pred = StreamingPredictor()
    a = make(pred)
    await feed_live(a, silence(1.0), False)
    a.append_agent_audio(pcm(0.5, 16000, amp=0.3), 16000)  # queued ahead: plays over the next 0.5 s
    await feed_live(a, silence(1.0), False)
    await settle(a)
    agent = np.concatenate([g for _, g in pred.streams[0].pushes])
    assert np.abs(agent[: int(0.9 * SR)]).max() == 0.0
    assert np.abs(agent[int(1.05 * SR) : int(1.45 * SR)]).max() > 0.2
    await a.cleanup()


async def test_reset_audio_starts_a_new_stream():
    pred = StreamingPredictor()
    a = make(pred)
    feed(a, pcm(1.0), True)
    await settle(a)
    a.reset_audio()
    feed(a, pcm(1.0), True)
    await settle(a)
    assert len(pred.streams) == 2
    assert sum(len(u) for u, _ in pred.streams[1].pushes) <= 1.0 * SR
    await a.cleanup()


async def test_streaming_false_uses_window_predict():
    pred = StreamingPredictor(eot=0.8)
    a = make(pred, streaming=False)
    feed(a, pcm(1.0), True)
    feed(a, silence(0.2), False)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE
    assert len(pred.calls) == 1 and not pred.streams
    await a.cleanup()


async def test_predictor_without_stream_falls_back_to_window_predict():
    pred = MockPredictor(eot=0.8)
    a = make(pred)
    feed(a, pcm(1.0), True)
    feed(a, silence(0.2), False)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE and len(pred.calls) == 1
    await a.cleanup()


async def test_stream_failure_restarts_the_stream():
    pred = StreamingPredictor()
    a = make(pred)
    feed(a, pcm(0.5), True)
    await settle(a)
    pred.streams[0].push = lambda *a_, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    feed(a, pcm(0.5), True)
    await settle(a)
    feed(a, pcm(0.5), True)
    await settle(a)
    assert len(pred.streams) == 2  # a failed commit discards the stream and a fresh one takes over
    await a.cleanup()


# ---------------------------------------------------------------- real (tiny, random) model


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from srota_turn.inference import build_model

    from test_analyzer import TINY_AUDIO_CONFIG

    config = {"format_version": 1, "architecture": "srota-turn", "encoder_config": TINY_AUDIO_CONFIG,
              "encoder_left_context_frames": 8,
              "fusion": {"d_model": 32, "n_layers": 1, "n_heads": 4, "ffn_mult": 2, "dropout": 0.0,
                         "left_context_s": 20.0},
              "fps": 12.5, "sample_rate": 16000}
    torch.manual_seed(0)
    model = build_model(config)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    out = tmp_path_factory.mktemp("tiny_stream")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(config))
    return out


async def test_tiny_model_decision_equals_one_pass_over_the_call(tiny_model_dir):
    torch = pytest.importorskip("torch")
    from srota_turn import SrotaTurn

    a = SrotaTurnAnalyzer(params=SrotaTurnParams(model=str(tiny_model_dir), device="cpu"))
    a.set_sample_rate(SR)
    speech, quiet = pcm(3.0), silence(0.3)
    feed(a, speech, True)
    feed(a, quiet, False)
    state, metrics = await a.analyze_end_of_turn()
    assert state in (EndOfTurnState.COMPLETE, EndOfTurnState.INCOMPLETE)

    user = np.frombuffer(speech + quiet, dtype=np.int16).astype(np.float32) / 32768.0
    n = (len(user) // HOP) * HOP
    wav = np.stack([user[:n], np.zeros(n, np.float32)])
    ref = SrotaTurn.from_pretrained(tiny_model_dir, device="cpu")
    with torch.no_grad():
        want = torch.sigmoid(ref.model(torch.from_numpy(wav[None]))["eot"][0, 0, -1]).item()
    assert metrics.probability == pytest.approx(want, abs=1e-5)
    await a.cleanup()


async def test_backlog_is_still_scored_when_the_worker_falls_behind():
    pred = StreamingPredictor(eot_value=0.2)
    a = make(pred)
    feed(a, pcm(3.0), True)  # faster than real time: commits queue up to the bound, the rest waits
    feed(a, silence(0.2), False)
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE and metrics.probability == pytest.approx(0.2)
    s = pred.streams[0]
    total = sum(len(u) for u, _ in s.pushes) + sum(len(u) for u, _ in s.peeks)
    assert total == (int(3.2 * SR) // HOP) * HOP
    await a.cleanup()


async def test_tiny_model_long_call_equals_predict_on_the_whole_call(tiny_model_dir):
    from srota_turn import SrotaTurn

    a = SrotaTurnAnalyzer(params=SrotaTurnParams(model=str(tiny_model_dir), device="cpu"))
    a.set_sample_rate(SR)
    rng = np.random.default_rng(3)
    speech = (0.1 * rng.standard_normal(int(30.0 * SR)) * 32767).astype(np.int16).tobytes()
    quiet = silence(0.3)
    await feed_live(a, speech, True)  # longer than the 24 s history: the stream keeps its own state
    await feed_live(a, quiet, False)
    _, metrics = await a.analyze_end_of_turn()

    user = np.frombuffer(speech + quiet, dtype=np.int16).astype(np.float32) / 32768.0
    want = SrotaTurn.from_pretrained(tiny_model_dir, device="cpu").predict(user, None)
    assert metrics.probability == pytest.approx(float(want.eot[0, -1]), abs=1e-5)
    await a.cleanup()


def test_quantize_param_reaches_the_model(tiny_model_dir):
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(model=str(tiny_model_dir), device="cpu", quantize="int8"))
    assert a._predictor.quantize == "int8"
    with pytest.raises(ValueError):
        SrotaTurnParams(quantize="int4")
