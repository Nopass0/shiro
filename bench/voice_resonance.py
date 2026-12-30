"""Test acoustic correction with a voiced harmonic guard on 112 frozen texts."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_clock import digest
from bench.voice_groups import run
from bench.voice_resonance_board import SIGNATURE, board
from bench.voice_tint_profile import Tint
from shira import mel_edges
from shira.mel_cadence import confidence
from shira.mel_dialogue import CENTRES
from shira.mel_emphasis import SOURCE

MODES = {"plain": ("expressive", False, False, "expressive")}
MODES.update(
    dict.fromkeys(
        ("held", "voice", "joint"), ("expressive", "edges", False, "expressive")
    )
)
PAIRS = (
    ("plain", "held"),
    ("plain", "voice"),
    ("plain", "joint"),
    ("held", "joint"),
    ("voice", "joint"),
)
FREQ = CENTRES.astype("f")[None]
HIGH = np.clip((FREQ - 3400) / 1950, 0, 1)


class Resonance(Tint):
    lift = True

    def residual(self, chars, hints, q, gain):
        delta = super().residual(chars, hints, q, gain)
        voiced = confidence(q)[:, None]
        f0 = np.float32(245.0) * np.exp(np.clip(q[:, :1] * 0.25, -1.1, 1.1))
        # Preserve the first harmonic, then gently attenuate the high noise
        # floor. Both terms vanish for unvoiced sibilants and quiet pauses.
        shift = np.exp(-0.5 * ((f0 - FREQ) / 55.0) ** 2)
        delta = delta * (1.0 - 0.88 * voiced * shift)
        delta -= 1.1 * voiced * HIGH
        if self.lift:
            delta += 0.55 * np.exp(-0.5 * ((f0 - FREQ) / 58.0) ** 2) * voiced
        return np.clip(delta, -3.4, 3.2)


class Held(Resonance):
    lift = False


def experiment(profile):
    held = Held(profile.source, profile.weights)

    def scope(voice, tag):
        if tag not in MODES or voice.identity != profile.source:
            raise ValueError("invalid resonance correction")

        def apply(mode, *args, **kwargs):
            if mode != "edges":
                raise ValueError("unexpected cadence control")
            variant = "body" if tag == "voice" else "steady"
            head = profile if tag == "joint" else held
            return head.adjust(variant, *args, **kwargs)

        return patch.object(mel_edges, "adjust", apply)

    return scope


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_resonance.json"))
    a = p.parse_args()
    model = Resonance.load(a.profile, SOURCE)
    if model is None:
        raise ValueError("invalid spectral weights")
    run(
        a,
        prompts=list(board()),
        expected=SIGNATURE,
        modes=MODES,
        pairs=PAIRS,
        scope=experiment(model),
        fingerprint={"tint": digest(a.profile), "trials": list(MODES)},
    )


if __name__ == "__main__":
    main()
