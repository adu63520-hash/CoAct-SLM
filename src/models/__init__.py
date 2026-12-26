"""CoAct-SLM dual-channel cooperative architecture and published baselines."""

from .coact_slm import (
    CoActSLM,
    SingleAgentMLP,
    MeanFieldOnlyNet,
    build_model,
)

__all__ = ["CoActSLM", "SingleAgentMLP", "MeanFieldOnlyNet", "build_model"]
