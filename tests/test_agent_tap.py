from pipecat.frames.frames import InterruptionFrame, OutputAudioRawFrame, TextFrame, TTSAudioRawFrame
from pipecat.tests.utils import SleepFrame, run_test

from conftest import MockPredictor, pcm, silence
from pipecat_srota_turn import SrotaTurnAgentAudioTap, SrotaTurnAnalyzer, SrotaTurnParams


def make():
    a = SrotaTurnAnalyzer(params=SrotaTurnParams(), predictor=MockPredictor())
    a.set_sample_rate(16000)
    a.append_audio(silence(1.0), False)  # now = 1 s
    return a


async def test_tap_forwards_frames_and_feeds_agent_channel():
    a = make()
    tap = SrotaTurnAgentAudioTap(a)
    frames = [
        TTSAudioRawFrame(audio=pcm(0.5, 24000), sample_rate=24000, num_channels=1),
        OutputAudioRawFrame(audio=pcm(0.5, 16000), sample_rate=16000, num_channels=1),
        TextFrame(text="hi"),
    ]
    down, _ = await run_test(tap, frames_to_send=frames,
                             expected_down_frames=[TTSAudioRawFrame, OutputAudioRawFrame, TextFrame])
    # ~1 s of agent audio queued from (now - 100 ms)
    lead = a.audio_buffer.agent_end - a.audio_buffer.now
    assert abs(lead - (16000 - 1600)) < 600  # soxr latency on the 24 kHz part


async def test_tap_drops_unplayed_audio_on_interruption():
    a = make()
    tap = SrotaTurnAgentAudioTap(a)
    frames = [
        TTSAudioRawFrame(audio=pcm(2.0, 24000), sample_rate=24000, num_channels=1),
        SleepFrame(sleep=0.05),  # let the queued audio frame be processed first
        InterruptionFrame(),
    ]
    fed = []
    original = a.append_agent_audio
    a.append_agent_audio = lambda *args: (fed.append(args), original(*args))
    down, _ = await run_test(tap, frames_to_send=frames)
    assert fed, "the audio was queued before the interruption"
    assert any(isinstance(f, InterruptionFrame) for f in down)  # forwarded
    assert a.audio_buffer.agent_end == a.audio_buffer.now
