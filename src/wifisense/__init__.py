"""wifisense: presence and breathing detection from WiFi Channel State Information."""

from .csi import CSIRecording
from .simulator import SCENARIOS, SimConfig, simulate

__all__ = ["CSIRecording", "SCENARIOS", "SimConfig", "simulate"]
__version__ = "0.1.0"
