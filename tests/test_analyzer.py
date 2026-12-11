import asyncio
import json

import numpy as np
import pytest

from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.metrics.metrics import TurnMetricsData

from conftest import MockPredictor, chunks, pcm, silence
from pipecat_srota_turn import SrotaTurnAnalyzer, SrotaTurnParams
from pipecat_srota_turn.buffer import model_window_samples

SR = 16000


def make(predictor=None, rate=16000, **params):
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(**params), predictor=predictor or MockPredictor())
    a.set_sample_rate(rate)
    return a


def feed(analyzer, buf, is_speech, rate=16000):
    states = [analyzer.append_audio(c, is_speech) for c in chunks(buf, rate)]
    return states


def speak_then_stop(analyzer, speech_s=1.0, rate=16000):
    feed(analyzer, pcm(speech_s, rate), True, rate)


# ---------------------------------------------------------------- params


def test_params_defaults_and_validation():
    p = SrotaTurnParams()
    assert (p.eot_threshold, p.int_threshold, p.window_s, p.context_s) == (0.31, 0.22, 20.0, 10.0)
    with pytest.raises(ValueError):
        SrotaTurnParams(eot_threshold=1.5)
    with pytest.raises(ValueError):
        SrotaTurnParams(window_s=5, context_s=10)
    with pytest.raises(ValueError):
        SrotaTurnParams(history_secs=5)


# ---------------------------------------------------------------- buffering / sample rates


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 48000])
async def test_input_sample_rate_is_converted_to_16k(rate):
    mock = MockPredictor(eot=0.9)
    a = make(mock, rate=rate)
    feed(a, pcm(2.0, rate), True, rate)
    assert abs(a.audio_buffer.now - 2 * SR) <= 0.035 * SR
    await a.analyze_end_of_turn()
    call = mock.calls[-1]
    assert call["sample_rate"] == 16000
    assert len(call["ch_a"]) % 1280 == 0 and len(call["ch_a"]) == len(call["ch_b"])
    assert np.abs(call["ch_a"]).max() > 0.05  # the tone survived resampling


async def test_snapshot_is_capped_to_one_model_window():
    mock = MockPredictor(eot=0.9)
    a = make(mock, history_secs=30)
    feed(a, pcm(25.0), True)
    await a.analyze_end_of_turn()
    assert len(mock.calls[-1]["ch_a"]) == model_window_samples(20.0)
    assert mock.calls[-1]["window_s"] == 20.0 and mock.calls[-1]["context_s"] == 10.0


async def test_too_little_audio_is_incomplete_without_inference():
    mock = MockPredictor(eot=0.9)
    a = make(mock)
    a.append_audio(pcm(0.04), True)
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE and metrics is None and not mock.calls


async def test_agent_audio_reaches_channel_b_time_aligned():
    mock = MockPredictor(eot=0.9)
    a = make(mock)
    # 1 s of user silence, then the bot speaks for 1 s (24 kHz TTS, real-time cadence), then 1 s silence
    feed(a, silence(1.0), False)
    bot = pcm(1.0, 24000, amp=0.5)
    for u, b in zip(chunks(silence(1.0)), chunks(bot, 24000)):
        a.append_audio(u, False)
        a.append_agent_audio(b, 24000)
    feed(a, silence(1.0), False)
    await a.analyze_end_of_turn()
    ch_b = mock.calls[-1]["ch_b"]
    active = np.flatnonzero(np.abs(ch_b) > 0.05)
    # the snapshot ends "now" (3 s); bot audio spans ~1-2 s, within soxr latency + one chunk
    t0 = (3 * SR - len(ch_b) + active[0]) / SR  # absolute time = now - len + index
    t1 = (3 * SR - len(ch_b) + active[-1]) / SR
    assert abs(t0 - 1.0) < 0.03 and abs(t1 - 2.0) < 0.03
    assert np.abs(mock.calls[-1]["ch_a"]).max() == 0.0


async def test_no_agent_audio_means_silent_channel_b():
    mock = MockPredictor(eot=0.9)
    a = make(mock)
    speak_then_stop(a)
    await a.analyze_end_of_turn()
    assert np.abs(mock.calls[-1]["ch_b"]).max() == 0.0


def test_stereo_agent_audio_is_downmixed():
    a = make()
    stereo = np.repeat(np.frombuffer(pcm(0.5), dtype=np.int16), 2).tobytes()
    a.append_audio(silence(0.5), False)
    a.append_agent_audio(stereo, 16000, num_channels=2)
    assert a.audio_buffer.agent_end - a.audio_buffer.now == SR // 2 - SR // 10


def test_same_bytes_object_is_only_buffered_once():
    a = make()
    buf = pcm(0.02)
    a.append_audio(buf, True)
    a.ingest_user_audio(buf)  # e.g. the interruption strategy saw the same frame
    assert a.audio_buffer.now == 320


async def test_clear_keeps_audio_history():
    a = make()
    speak_then_stop(a)
    a.clear()
    assert not a.speech_triggered and a.audio_buffer.now == SR
    a.reset_audio()
    assert a.audio_buffer.now == 0


# ---------------------------------------------------------------- decisions


@pytest.mark.parametrize("eot,expected", [(0.9, EndOfTurnState.COMPLETE), (0.31, EndOfTurnState.COMPLETE),
                                          (0.30, EndOfTurnState.INCOMPLETE), (0.05, EndOfTurnState.INCOMPLETE)])
async def test_complete_vs_incomplete_from_eot(eot, expected):
    a = make(MockPredictor(eot=eot))
    speak_then_stop(a)
    feed(a, silence(0.2), False)  # VAD stop_secs
    state, metrics = await a.analyze_end_of_turn()
    assert state == expected
    assert isinstance(metrics, TurnMetricsData)
    assert metrics.probability == pytest.approx(eot, abs=1e-6)
    assert metrics.is_complete == (expected == EndOfTurnState.COMPLETE)
    assert a.speech_triggered == (expected == EndOfTurnState.INCOMPLETE)
    assert a.last_result.eot == pytest.approx(eot, abs=1e-6)


async def test_custom_threshold():
    a = make(MockPredictor(eot=0.5), eot_threshold=0.6)
    speak_then_stop(a)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE


async def test_fallback_timeout_completes_without_model():
    mock = MockPredictor(eot=0.0)
    a = make(mock, stop_secs=1.0, recheck_secs=0)
    speak_then_stop(a)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE
    n_calls = len(mock.calls)
    states = feed(a, silence(1.2), False)
    first = states.index(EndOfTurnState.COMPLETE)
    assert 0.98 <= (first + 1) * 0.02 <= 1.02  # exactly stop_secs of silence
    # the stop strategy then asks for metrics: answered without inference
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE and metrics is None
    assert len(mock.calls) == n_calls
    assert not a.speech_triggered


def test_no_fallback_before_any_speech():
    a = make(stop_secs=0.5)
    assert all(s == EndOfTurnState.INCOMPLETE for s in feed(a, silence(2.0), False))


def test_speech_resets_silence_counter():
    a = make(stop_secs=0.5, recheck_secs=0)
    speak_then_stop(a)
    assert EndOfTurnState.COMPLETE not in feed(a, silence(0.4), False)
    speak_then_stop(a, 0.2)
    assert EndOfTurnState.COMPLETE not in feed(a, silence(0.4), False)


async def test_background_recheck_completes_before_fallback():
    mock = MockPredictor(eot=[0.1, 0.1, 0.8])
    a = make(mock, stop_secs=3.0, recheck_secs=0.2)
    speak_then_stop(a)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE
    completed_at = None
    for i, c in enumerate(chunks(silence(2.0))):
        if a.append_audio(c, False) == EndOfTurnState.COMPLETE:
            completed_at = (i + 1) * 0.02
            break
        await asyncio.sleep(0.005)  # real time passes; the worker thread finishes
    assert completed_at is not None and completed_at < 1.0
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE
    assert metrics.probability == pytest.approx(0.8, abs=1e-6)


async def test_recheck_result_is_discarded_when_user_resumes():
    mock = MockPredictor(eot=[0.1, 0.9], delay_s=0.05)
    a = make(mock, stop_secs=3.0, recheck_secs=0.02)
    speak_then_stop(a)
    await a.analyze_end_of_turn()
    a.append_audio(silence(0.04), False)  # submits a re-check
    a.append_audio(pcm(0.02), True)  # user talks again before it returns
    await asyncio.sleep(0.15)
    assert a.append_audio(silence(0.02), False) == EndOfTurnState.INCOMPLETE


async def test_inference_error_falls_back_to_timeout():
    a = make(MockPredictor(fail=True), stop_secs=0.5)
    speak_then_stop(a)
    state, metrics = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.INCOMPLETE and metrics is None
    assert EndOfTurnState.COMPLETE in feed(a, silence(0.6), False)


async def test_inference_runs_off_the_event_loop():
    mock = MockPredictor(eot=0.9, delay_s=0.3)
    a = make(mock)
    speak_then_stop(a)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    t = asyncio.create_task(ticker())
    state, _ = await a.analyze_end_of_turn()
    t.cancel()
    assert state == EndOfTurnState.COMPLETE
    assert ticks >= 10  # the loop kept running during the 300 ms model call
    assert mock.threads[-1].startswith("srota-turn")
    await a.cleanup()
    assert a._executor is None
    # usable again after cleanup (Pipecat re-applies strategies)
    speak_then_stop(a)
    state, _ = await a.analyze_end_of_turn()
    assert state == EndOfTurnState.COMPLETE


# ---------------------------------------------------------------- Pipecat stop strategy wiring


async def test_works_inside_turn_analyzer_stop_strategy(setup_ns):
    from pipecat.frames.frames import InputAudioRawFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame
    from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy

    a = SrotaTurnAnalyzer(params=SrotaTurnParams(), predictor=MockPredictor(eot=0.9))
    strategy = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=a, wait_for_transcript=False)
    stopped = []

    async def on_stopped(_s, *args):
        stopped.append(args)

    strategy.add_event_handler("on_user_turn_stopped", on_stopped)
    await strategy.setup(setup_ns)
    assert a.sample_rate == 16000
    await strategy.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    for c in chunks(pcm(1.0)):
        await strategy.process_frame(InputAudioRawFrame(audio=c, sample_rate=16000, num_channels=1))
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await asyncio.sleep(0.05)
    assert stopped, "turn should end on the Srota-Turn COMPLETE verdict"
    await strategy.cleanup()


# ---------------------------------------------------------------- tiny real model (no real weights)

TINY_AUDIO_CONFIG = {
    "num_mel_bins": 128, "d_model": 32, "encoder_layers": 1, "encoder_attention_heads": 4,
    "encoder_ffn_dim": 64, "downsample_hidden_size": 8, "output_dim": 16, "n_window": 50,
    "n_window_infer": 800,
}


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("srota_turn")
    from safetensors.torch import save_file
    from srota_turn.inference import build_model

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
    out = tmp_path_factory.mktemp("tiny_srota")
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(config))
    return out


async def test_tiny_random_srota_turn_end_to_end(tiny_model_dir):
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(model=str(tiny_model_dir), device="cpu"))
    a.set_sample_rate(16000)
    feed(a, pcm(3.0), True)
    a.append_agent_audio(pcm(1.0, 24000), 24000)
    feed(a, silence(0.2), False)
    state, metrics = await a.analyze_end_of_turn()
    assert state in (EndOfTurnState.COMPLETE, EndOfTurnState.INCOMPLETE)
    assert 0.0 <= metrics.probability <= 1.0
    r = a.last_result
    assert 0.0 <= r.interruption <= 1.0 and r.audio_secs == pytest.approx(3.12, abs=0.1)
    await a.cleanup()
