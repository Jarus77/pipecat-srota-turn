"""Minimal Pipecat voice bot using Srota-Turn for end-of-turn and barge-in decisions.

Run with the Pipecat development runner (opens a local WebRTC client):

    pip install "pipecat-ai[silero,deepgram,cartesia,openai,webrtc,runner]" pipecat-srota-turn
    export DEEPGRAM_API_KEY=... CARTESIA_API_KEY=... OPENAI_API_KEY=...
    python examples/bot.py

Set SROTA_TURN_MODEL to a local directory (config.json + model.safetensors) to avoid the
Hugging Face download, and SROTA_TURN_DEVICE to "cuda" / "cpu".
"""

from __future__ import annotations

import os

from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from pipecat_srota_turn import (
    SrotaTurnAgentAudioTap,
    SrotaTurnAnalyzer,
    SrotaTurnInterruptionStrategy,
    SrotaTurnParams,
)

SYSTEM_PROMPT = "You are a friendly voice assistant. Keep answers short and conversational."

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "daily": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


def build_turn_taking() -> tuple[SrotaTurnAnalyzer, UserTurnStrategies, SrotaTurnAgentAudioTap]:
    """One analyzer shared by the stop strategy, the interruption strategy and the agent tap."""
    analyzer = SrotaTurnAnalyzer(
        params=SrotaTurnParams(
            model=os.getenv("SROTA_TURN_MODEL", "Suraj527/srota-turn"),
            device=os.getenv("SROTA_TURN_DEVICE") or None,
            eot_threshold=0.31,
            int_threshold=0.22,
        )
    )
    strategies = UserTurnStrategies(
        start=[SrotaTurnInterruptionStrategy(analyzer=analyzer)],
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=analyzer)],
    )
    return analyzer, strategies, SrotaTurnAgentAudioTap(analyzer)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    stt = DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"])
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"])
    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        settings=CartesiaTTSService.Settings(voice=os.getenv("CARTESIA_VOICE_ID", "71a7ad14-091c-4e8e-a314-022ece01c121")),
    )

    _, strategies, agent_tap = build_turn_taking()
    context = LLMContext([{"role": "system", "content": SYSTEM_PROMPT}])
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # stop_secs=0.2 (the default) means Srota-Turn's P(eot) is read ~200 ms after the
            # user stops speaking, which is where its thresholds were tuned.
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            user_turn_strategies=strategies,
        ),
    )

    pipeline = Pipeline([
        transport.input(),
        stt,
        aggregators.user(),
        llm,
        tts,
        transport.output(),
        agent_tap,  # after output: sees bot audio at playback pace, minus interrupted audio
        aggregators.assistant(),
    ])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        logger.info("Client connected")
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info("Client disconnected")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.run(worker)


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point used by the Pipecat development runner and Pipecat Cloud."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
