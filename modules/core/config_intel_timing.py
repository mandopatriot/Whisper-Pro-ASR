"""EXPERIMENT-ONLY switches for INTEL-WHISPER segment timing (exp/intel-segment-timing).

This branch is a measurement build and is never merged. Every switch defaults to today's
behaviour, so the build with no INTEL_EXP_* variables set decodes exactly like main.
"""

import os


def _str(name: str, default: str) -> str:
    return os.environ.get(name, default).strip().lower()


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


#: zero (today), fade (raised cosine across each pad zone), attenuate (floor outside speech).
INTEL_EXP_MASK = _str("INTEL_EXP_MASK", "zero")
#: Ramp length for ``attenuate``, placed just outside each padded edge.
INTEL_EXP_FADE_MS = _float("INTEL_EXP_FADE_MS", 50.0)
#: Gain outside speech for ``attenuate``, in dB.
INTEL_EXP_FLOOR_DB = _float("INTEL_EXP_FLOOR_DB", -30.0)
#: VAD pad for the INTEL mask only; negative means "use VAD_SPEECH_PAD_MS".
INTEL_EXP_PAD_MS = _float("INTEL_EXP_PAD_MS", -1.0)
#: Timestamp correction: off (today) or on.
INTEL_EXP_CORRECT = _str("INTEL_EXP_CORRECT", "off")
#: Lead before the detector's unpadded speech start (and after its end), in ms.
INTEL_EXP_LEAD_MS = _float("INTEL_EXP_LEAD_MS", 100.0)
#: Greedy repetition penalty; negative means "the engine's default (1.15)".
INTEL_EXP_REP_PENALTY = _float("INTEL_EXP_REP_PENALTY", -1.0)
#: Directory to write each request's unpadded/padded VAD regions to as JSON, empty for none.
INTEL_EXP_DUMP_DIR = os.environ.get("INTEL_EXP_DUMP_DIR", "").strip()
