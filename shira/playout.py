"""Causal speech playout hints. One constant-size history per local voice worker."""

from __future__ import annotations

import os
from collections import deque

MAX_HOLD_MS = 300


def cpu_budget():
    """Respect a restricted process affinity. No third party system package needed."""
    try:
        if os.name == "nt":
            import ctypes

            k = ctypes.WinDLL("kernel32", use_last_error=True)
            word = ctypes.c_size_t
            mask, system = word(), word()
            get_mask = k.GetProcessAffinityMask
            get_mask.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(word),
                ctypes.POINTER(word),
            )
            get_mask.restype = ctypes.c_int
            if get_mask(ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)):
                return max(1, int(mask.value).bit_count())
        elif hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except (OSError, AttributeError, ValueError):
        pass
    return os.cpu_count() or 1


def voice_pools(budget):
    """ASR and TTS widths. Leave room for the device and simulator."""
    return (1 if budget <= 4 else 2, 1 if budget <= 2 else 2)


class Lead:
    """Adjust a short initial reserve using only previous completed turns.

    The hint is a clock limit, never a sleep. A later packet or end marker
    can release the first packet early. For a short initial sound, the last
    four gaps also protect against an expensive transition into full speech.
    """

    def __init__(self):
        self.history = deque(maxlen=6)

    def finish(self, gap_ms):
        if 0 <= gap_ms < float("inf"):
            self.history.append(min(float(gap_ms), 1000.0))

    def suggest(self, initial_ms, duration_ms):
        if not 0 < initial_ms < float("inf") or not 0 < duration_ms < float("inf"):
            return 0
        # Use the second-largest recent worst gap to resist an isolated
        # preemption. A short first chunk can run out even on an idle host.
        previous = sorted(self.history)[-2] if len(self.history) >= 2 else 0
        short = duration_ms < 315.0
        recent = max(list(self.history)[-4:], default=0.0) if short else 0.0
        horizon = max(0.6 * initial_ms, 1.45 * previous, 1.4 * recent)
        cap = MAX_HOLD_MS if previous > 500 else 200
        return round(max(0.0, min(cap, horizon + 10.0 - duration_ms)))
