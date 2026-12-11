import numpy as np
import pytest

from pipecat_srota_turn.buffer import (
    DualChannelBuffer,
    StreamResampler,
    model_window_samples,
    pcm16_to_float,
)

SR = 16000


def test_window_matches_srota_turn_grid():
    # 20 s -> 19 chunks of 13 frames x 1280 samples (same rounding as srota_turn._to_frames)
    assert model_window_samples(20.0) == 19 * 13 * 1280
    assert model_window_samples(0.1) == 13 * 1280  # at least one chunk


def test_window_is_single_window_in_srota_turn():
    inference = pytest.importorskip("srota_turn.inference")
    n_frames = model_window_samples(20.0) // 1280
    win = inference._to_frames(20.0, 12.5, 13, "round")
    ctx = inference._to_frames(10.0, 12.5, 13, "ceil")
    assert len(inference._window_plan(n_frames, win, ctx)) == 1


def test_pcm16_to_float_mono_and_stereo_downmix():
    mono = np.array([0, 16384, -32768], dtype=np.int16).tobytes()
    np.testing.assert_allclose(pcm16_to_float(mono), [0.0, 0.5, -1.0])
    stereo = np.array([16384, 0, -16384, -16384], dtype=np.int16).tobytes()
    np.testing.assert_allclose(pcm16_to_float(stereo, num_channels=2), [0.25, -0.5])


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000])
def test_stream_resampler_preserves_duration(rate):
    rs = StreamResampler(rate)
    total = 0
    chunk = int(rate * 0.02)
    for _ in range(100):  # 2 s in 20 ms chunks
        total += len(rs.process(np.zeros(chunk, dtype=np.float32)))
    # soxr HQ streaming holds back a small constant delay (~12-30 ms); nothing accumulates
    assert 0 <= 2 * SR - total <= 0.035 * SR


def test_stream_resampler_preserves_tone_frequency():
    rate = 48000
    rs = StreamResampler(rate)
    t = np.arange(rate) / rate
    out = np.concatenate([rs.process(c) for c in np.split(np.sin(2 * np.pi * 440 * t).astype(np.float32), 50)])
    spec = np.abs(np.fft.rfft(out[2000:] * np.hanning(len(out) - 2000)))
    peak_hz = np.argmax(spec) * SR / (len(out) - 2000)
    assert abs(peak_hz - 440) < 5


def test_stream_resampler_rejects_bad_rate():
    with pytest.raises(ValueError):
        StreamResampler(0)


def test_user_clock_and_realtime_agent_alignment():
    buf = DualChannelBuffer(history_samples=10 * SR)
    for i in range(50):  # 1 s: user and agent arrive together in 20 ms chunks
        buf.append_user(np.full(320, 0.1, dtype=np.float32))
        buf.append_agent(np.full(320, float(i), dtype=np.float32))
    assert buf.now == SR
    user, agent = buf.snapshot(SR)
    assert len(user) == len(agent) == SR
    # real-time agent chunks cover the span of the user chunk that just arrived (no lag)
    assert agent[0] == 0.0 and agent[-1] == 49.0
    assert agent[320 * 10 + 5] == 10.0
    assert buf.agent_end == buf.now


def test_burst_agent_audio_is_queued_into_the_future():
    buf = DualChannelBuffer(history_samples=10 * SR)
    buf.append_user(np.zeros(SR // 2, dtype=np.float32))  # now = 0.5 s
    buf.append_agent(np.ones(SR, dtype=np.float32))  # TTS burst: 1 s of audio at once
    assert buf.agent_end == SR // 2 - SR // 10 + SR  # backdated by at most 100 ms
    buf2 = DualChannelBuffer(history_samples=10 * SR)
    buf2.append_user(np.zeros(SR // 2, dtype=np.float32))
    buf2.append_agent(np.ones(320, dtype=np.float32))  # first 20 ms chunk: just played
    buf2.append_agent(np.ones(SR, dtype=np.float32))  # rest of the burst: queued
    assert buf2.agent_end == SR // 2 + SR
    _, agent = buf2.snapshot(SR)
    assert agent[-320:].min() == 1.0 and agent[:-320].max() == 0.0
    buf2.append_user(np.zeros(SR // 4, dtype=np.float32))  # 0.25 s later
    _, agent = buf2.snapshot(SR)
    assert agent[-(SR // 4 + 320) :].min() == 1.0 and agent[: -(SR // 4 + 320)].max() == 0.0


def test_interruption_drops_unplayed_agent_audio():
    buf = DualChannelBuffer(history_samples=10 * SR)
    buf.append_user(np.zeros(SR, dtype=np.float32))
    buf.append_agent(np.ones(2 * SR, dtype=np.float32))
    buf.append_user(np.zeros(SR // 2, dtype=np.float32))
    buf.drop_unplayed_agent()
    assert buf.agent_end == buf.now
    buf.append_user(np.zeros(SR // 2, dtype=np.float32))
    _, agent = buf.snapshot(2 * SR)
    # burst started at 0.9 s (100 ms backdate); played part (0.9-1.5 s) kept, the rest gone
    assert agent[SR - SR // 10 : 3 * SR // 2].min() == 1.0
    assert agent[3 * SR // 2 :].max() == 0.0
    assert agent[: SR - SR // 10].max() == 0.0
    # new agent audio is placed at "now", not after the dropped audio
    buf.append_agent(np.ones(10, dtype=np.float32))
    assert buf.agent_end == buf.now


def test_history_is_bounded_and_alignment_survives_compaction():
    hist = 2 * SR
    buf = DualChannelBuffer(history_samples=hist)
    marker_at = None
    for i in range(500):  # 10 s of 20 ms chunks
        buf.append_user(np.zeros(320, dtype=np.float32))
        if i == 450:
            marker_at = buf.now
            buf.append_agent(np.array([1.0], dtype=np.float32))
    assert buf.available <= 2 * hist + hist  # bounded by the allocation
    user, agent = buf.snapshot(hist)
    assert len(user) == hist
    idx = int(np.flatnonzero(agent)[0])
    assert buf.now - hist + idx == marker_at - 1  # a just-played sample covers [now-1, now)


def test_oversized_user_chunk_keeps_latest_history():
    buf = DualChannelBuffer(history_samples=SR)
    x = np.arange(3 * SR, dtype=np.float32)
    buf.append_user(x)
    assert buf.now == 3 * SR
    user, agent = buf.snapshot(10 * SR)
    np.testing.assert_array_equal(user, x[-SR:])
    assert agent.sum() == 0


def test_snapshot_shorter_than_available_and_reset():
    buf = DualChannelBuffer(history_samples=SR)
    buf.append_user(np.arange(100, dtype=np.float32))
    user, _ = buf.snapshot(10)
    np.testing.assert_array_equal(user, np.arange(90, 100))
    buf.reset()
    assert buf.now == 0 and buf.available == 0
