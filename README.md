# pipecat-srota-turn

A [Pipecat](https://github.com/pipecat-ai/pipecat) plugin that lets a voice agent use
[Srota-Turn](https://huggingface.co/Suraj527/srota-turn), an open, causal, two-channel
turn-taking model ([training code](https://github.com/Jarus77/srota-turn)), for:

- **End of turn.** `SrotaTurnAnalyzer` replaces `LocalSmartTurnAnalyzerV3`. A Srota-Turn
  stream follows the call in the background (user **and** agent audio); when VAD reports
  that the user stopped, it scores only the newest audio and returns COMPLETE if
  P(end of turn) >= 0.31.
- **Barge-in vs backchannel.** `SrotaTurnInterruptionStrategy` is a Pipecat user-turn
  *start* strategy. While the bot is talking, it lets user speech interrupt only when the
  model's interruption head says P(interruption) >= 0.22. A "mm-hm" or "yeah" leaves the
  bot talking.
- **Agent audio.** `SrotaTurnAgentAudioTap` is a pass-through processor that feeds the
  bot's own playback into the model's second channel, aligned in time with the
  microphone.

Built and tested against **pipecat-ai 1.18.0**, using the `UserTurnStrategies` API
(`TurnAnalyzerUserTurnStopStrategy` plus start strategies). In this version
`TransportParams` no longer takes `turn_analyzer=`.

## Install

```bash
# 1. Srota-Turn (code only; the ~800 MB weights download on first use)
GIT_LFS_SKIP_SMUDGE=1 pip install git+https://huggingface.co/Suraj527/srota-turn
# 2. this plugin
pip install git+https://github.com/Jarus77/pipecat-srota-turn
```

Dependencies: `pipecat-ai>=1.18.0`, `numpy`, `soxr`, `srota-turn` (which brings in
`torch`, `safetensors` and `huggingface_hub`).

## Minimal pipeline

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair, LLMUserAggregatorParams)
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat_srota_turn import (SrotaTurnAgentAudioTap, SrotaTurnAnalyzer,
                                SrotaTurnInterruptionStrategy, SrotaTurnParams)

analyzer = SrotaTurnAnalyzer(params=SrotaTurnParams())          # loads the model once
aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
    vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
    user_turn_strategies=UserTurnStrategies(
        start=[SrotaTurnInterruptionStrategy(analyzer=analyzer)],
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)],
    ),
))

pipeline = Pipeline([
    transport.input(), stt, aggregators.user(), llm, tts,
    transport.output(),
    SrotaTurnAgentAudioTap(analyzer),   # bot audio -> agent channel
    aggregators.assistant(),
])
```

The same `analyzer` instance must be shared by all three pieces, so they use one model
and one set of buffers. For end of turn only, leave out `start=[...]`; Pipecat's
default VAD/transcription start strategies are then used. A full runnable bot is in
[`examples/bot.py`](examples/bot.py).

## Parameters (`SrotaTurnParams`)

| name | default | meaning |
|---|---|---|
| `model` | `"Suraj527/srota-turn"` | HF repo id or local dir with `config.json` + `model.safetensors` |
| `device` | `None` | torch device; `None` uses CUDA when available, otherwise CPU |
| `amp` | `True` | bf16 autocast on CUDA (as in evaluation) |
| `quantize` | `None` | `"int8"`: int8 weights on CPU, about 2x faster per step, slightly different scores |
| `eot_threshold` | `0.31` | COMPLETE when P(eot) >= this |
| `int_threshold` | `0.22` | default barge-in threshold for the interruption strategy |
| `window_s` | `20.0` | `predict`'s window length (rounded to the 1.04 s chunk grid, i.e. 19.76 s); used by the stream and by window mode |
| `context_s` | `10.0` | `predict`'s warm-up context (10.4 s on the chunk grid) |
| `stop_secs` | `3.0` | fallback: this much silence after VAD stop ends the turn regardless of the model |
| `recheck_secs` | `0.4` | after an INCOMPLETE verdict, re-run in the background every N s of silence; `0` disables |
| `history_secs` | `24.0` | audio kept in memory per channel |
| `streaming` | `True` | follow the call with `SrotaTurn.stream()` and score only new audio; `False` = window mode |
| `stream_lag_secs` | `0.1` | streaming: audio newer than this is scored at decisions but not committed yet |
| `stream_hop_secs` | `0.16` | streaming: commit settled audio in steps of about this much |

`SrotaTurnInterruptionStrategy(analyzer, int_threshold=None, min_speech_secs=0.24,
check_interval_secs=0.16, max_decision_secs=1.5)`:

- If the bot is silent, the user turn starts as soon as VAD fires.
- If the bot is speaking, the model is checked every 0.16 s of user speech, starting
  after 0.24 s. The turn starts once P(int) >= threshold.
- If the user is still talking after 1.5 s, or the bot stops first, the turn starts
  anyway.
- If VAD stops before the threshold is crossed, the speech is treated as a backchannel.
  The bot keeps talking and the backchannel's transcript is dropped from the user
  aggregation.

`SrotaTurnAnalyzer(predictor=...)` accepts any object with `SrotaTurn.predict`'s
signature, for tests or a remote model. `analyzer.last_result` holds the latest
`eot` / `interruption` / `agent_eot` values and the inference time. Each verdict is also
pushed as a Pipecat `TurnMetricsData` (`probability` = P(eot)).

## How it works

- **Timeline.** User audio is the clock: each user sample advances "now". Both channels
  are resampled to 16 kHz (streaming soxr) and kept in one preallocated rolling buffer.
- **Agent alignment.** Agent audio is scheduled like a playback queue: a chunk goes at
  `max(end of previous agent audio, now - min(len, 100 ms))`.
  - With the tap **after `transport.output()`** (recommended), frames arrive at playback
    pace, because the output transport forwards them only after writing them. Each chunk
    then covers the span that just elapsed (measured within about 10 ms in tests).
    Audio dropped by an interruption never reaches the tap.
  - With the tap **before the output transport** (for example right after TTS), bursts
    of TTS audio are queued into the future and play out against the user clock. On
    `InterruptionFrame` the unplayed part is dropped. This is less exact because
    transport buffering and network jitter are not modelled.
  - With no tap, the agent channel is silence. Turn detection still works, but the model
    loses the agent-side cues.
- **Inference (streaming, the default).** The model runs in a dedicated single worker
  thread, so the event loop never blocks. A Srota-Turn stream (`SrotaTurn.stream()`)
  follows the call: every `stream_hop_secs` (0.16 s) the settled audio is committed to it,
  and a decision only scores the audio since the last commit (`peek`). Audio newer than
  `stream_lag_secs` (0.1 s) is not committed yet, so agent playback reported a little
  late still lands on the right frames. The scores equal `SrotaTurn.predict` on the whole
  call so far. The decision reads the last frame (row 0 = user), because the model is
  causal.
- **Inference (window mode).** With `streaming=False`, each decision re-runs the model on
  the most recent 19.76 s instead (one forward pass, much slower on CPU).
- **When eot is read.** VAD's default `stop_secs=0.2` means P(eot) is first read about
  200 ms after the user stops, which is where the thresholds were tuned. If that read is
  INCOMPLETE, background re-checks continue during the silence (`recheck_secs`).
  `stop_secs` is the hard fallback.
- **Audio history across turns.** Unlike smart-turn, `clear()` keeps the audio history,
  because the model uses conversational context. `reset_audio()` wipes it.

## Latency

- **CPU, streaming (default).** On an Apple M1, one stream step takes about 80 ms whether it
  covers 80 or 160 ms of audio, so the background commits keep up in real time and a
  decision adds roughly one step on top of the 0.2 s VAD stop. Measure on your own
  hardware: slower x86 cores can be about 1.5x slower.
- **CPU, window mode.** About 0.5–1.4 s per decision (re-runs ~20 s of audio, fp32).
- **GPU.** Much faster (bf16).
- **Memory.** The model needs about 1 GB of RAM in fp32.
- **During barge-in checks.** These run while the bot speaks, roughly every 160 ms of user
  speech, and skip a tick if the previous check is still running. On a slow CPU the
  barge-in decision falls back to `max_decision_secs`.

## Limitations

- **Language.** English only.
- **Thresholds.** 0.31 / 0.22 were tuned for best balanced accuracy on TurnBench dev. Tune
  them on your own traffic: echo, codecs and the TTS voice all shift the probabilities.
- **Interruption strategy.** Use it *instead of* `VADUserTurnStartStrategy` /
  `TranscriptionUserTurnStartStrategy`. With the default `StrategyMode.FIRST`, those
  would start a turn (and interrupt the bot) on any speech or transcript, bypassing the
  backchannel filter. The trade-off: if VAD misses speech completely, no transcription
  fallback starts the turn.
- **Echo.** The microphone channel should be echo-cancelled. Bot audio leaking into the
  user channel looks like the user talking.
- **Assumed audio format.** Input audio is assumed to be mono int16 (Pipecat's default).
  Agent audio may be multi-channel; it is averaged to mono.
- **Clock.** If the input stops delivering audio (for example a muted client track), the
  user clock stops and real-time agent audio piles up at the current position.
- **Not tested here.** This package was tested with a mock predictor and a tiny randomly
  initialised Srota-Turn. The real weights were not exercised in this repo's tests.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests use a scripted mock predictor and a tiny randomly initialised Srota-Turn built
from `srota_turn.inference.build_model`. They never download or load the real weights.

## License

Apache-2.0
