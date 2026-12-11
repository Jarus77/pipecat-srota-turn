"""Pipecat plugin: Srota-Turn end-of-turn detection and barge-in vs backchannel decisions."""

from pipecat_srota_turn.agent_tap import SrotaTurnAgentAudioTap
from pipecat_srota_turn.analyzer import SrotaTurnAnalyzer, SrotaTurnResult, TurnPredictor
from pipecat_srota_turn.interruption import SrotaTurnInterruptionStrategy
from pipecat_srota_turn.params import SrotaTurnParams

__version__ = "0.2.0"
__all__ = [
    "SrotaTurnAgentAudioTap",
    "SrotaTurnAnalyzer",
    "SrotaTurnInterruptionStrategy",
    "SrotaTurnParams",
    "SrotaTurnResult",
    "TurnPredictor",
    "__version__",
]
