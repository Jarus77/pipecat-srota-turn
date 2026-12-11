import asyncio

import pytest

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)

from conftest import MockPredictor, chunks, pcm
from pipecat_srota_turn import SrotaTurnAnalyzer, SrotaTurnInterruptionStrategy, SrotaTurnParams


async def make(setup_ns, interruption=0.0, delay_s=0.0, **kwargs):
    mock = MockPredictor(eot=0.5, interruption=interruption, delay_s=delay_s)
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(), predictor=mock)
    a.set_sample_rate(16000)
    s = SrotaTurnInterruptionStrategy(analyzer=a, **kwargs)
    events = {"started": 0, "reset": 0}

    async def on_started(_s, _params):
        events["started"] += 1
        await s.handle_user_turn_started()  # what the turn controller does

    async def on_reset(_s):
        events["reset"] += 1

    s.add_event_handler("on_user_turn_started", on_started)
    s.add_event_handler("on_reset_aggregation", on_reset)
    await s.setup(setup_ns)
    return s, a, mock, events


async def speak(s, seconds, settle=0.0):
    for c in chunks(pcm(seconds)):
        await s.process_frame(InputAudioRawFrame(audio=c, sample_rate=16000, num_channels=1))
        if settle:
            await asyncio.sleep(settle)


async def test_bot_silent_turn_starts_immediately(setup_ns):
    s, _, mock, ev = await make(setup_ns)
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    assert ev["started"] == 1 and not mock.calls


async def test_backchannel_while_bot_speaks_does_not_start_turn(setup_ns):
    s, _, mock, ev = await make(setup_ns, interruption=0.05)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.6, settle=0.002)
    await s.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await asyncio.sleep(0.02)
    assert ev["started"] == 0
    assert mock.calls, "the model was consulted"
    # the backchannel's transcript must not leak into the next user turn
    await s.process_frame(TranscriptionFrame(text="mm-hm", user_id="u", timestamp="0"))
    assert ev["reset"] == 1
    await s.cleanup()


async def test_real_interruption_starts_turn(setup_ns):
    s, a, mock, ev = await make(setup_ns, interruption=0.6)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.6, settle=0.002)
    await asyncio.sleep(0.02)
    assert ev["started"] == 1  # exactly once
    assert a.last_result.interruption == pytest.approx(0.6, abs=1e-6)
    await s.cleanup()


async def test_threshold_boundary_uses_analyzer_default(setup_ns):
    s, _, _, ev = await make(setup_ns, interruption=0.221)  # just above (float32 outputs)
    assert s.int_threshold == 0.22
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.4, settle=0.002)
    await asyncio.sleep(0.02)
    assert ev["started"] == 1


async def test_custom_threshold(setup_ns):
    s, _, _, ev = await make(setup_ns, interruption=0.5, int_threshold=0.7)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.5, settle=0.002)
    await asyncio.sleep(0.02)
    assert ev["started"] == 0


async def test_no_check_before_min_speech(setup_ns):
    s, _, mock, ev = await make(setup_ns, interruption=0.9, min_speech_secs=0.3)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.28, settle=0.002)
    await asyncio.sleep(0.02)
    assert not mock.calls and ev["started"] == 0


async def test_long_speech_starts_turn_without_model_decision(setup_ns):
    s, _, _, ev = await make(setup_ns, interruption=0.0, max_decision_secs=0.5)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.6)
    assert ev["started"] == 1
    await s.cleanup()


async def test_bot_stopping_mid_utterance_starts_turn(setup_ns):
    s, _, _, ev = await make(setup_ns, interruption=0.0)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    await speak(s, 0.1)
    await s.process_frame(BotStoppedSpeakingFrame())
    assert ev["started"] == 1
    await s.cleanup()


async def test_checks_are_non_blocking_and_stale_results_ignored(setup_ns):
    # slow model: the strategy must keep consuming frames while a check is in flight
    s, _, mock, ev = await make(setup_ns, interruption=0.9, delay_s=0.2)
    await s.process_frame(BotStartedSpeakingFrame())
    await s.process_frame(VADUserStartedSpeakingFrame(start_secs=0.2))
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await speak(s, 0.3)  # 15 frames, would take >= 0.2 s if a check blocked
    assert loop.time() - t0 < 0.1
    # user stops before the result arrives: the late "interruption" must be ignored
    await s.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await asyncio.sleep(0.3)
    assert ev["started"] == 0
    await s.cleanup()


async def test_shares_buffer_with_stop_strategy_without_double_counting(setup_ns):
    s, a, _, _ = await make(setup_ns)
    frame = InputAudioRawFrame(audio=pcm(0.02), sample_rate=16000, num_channels=1)
    await s.process_frame(frame)  # start strategy sees it first...
    a.append_audio(frame.audio, True)  # ...then the stop strategy's analyzer
    assert a.audio_buffer.now == 320


def test_rejects_bad_args():
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(), predictor=MockPredictor())
    with pytest.raises(ValueError):
        SrotaTurnInterruptionStrategy(analyzer=a, int_threshold=2.0)
    with pytest.raises(ValueError):
        SrotaTurnInterruptionStrategy(analyzer=a, check_interval_secs=0)
