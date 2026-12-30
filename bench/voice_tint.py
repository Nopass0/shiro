"""Compare a small learned spectral correction, contour, and both together."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

from bench.voice_clock import digest
from bench.voice_groups import run
from bench.voice_tint_board import SIGNATURE, board
from bench.voice_tint_profile import PROFILES, Tint
from shira import mel_edges
from shira.mel_emphasis import SOURCE

MODES = {"plain": ("clear", False, False, "narrow")}
MODES.update(
    dict.fromkeys(("edge", "body", "steady"), ("clear", "edges", False, "narrow"))
)
PAIRS = (
    ("plain", "edge"),
    ("plain", "body"),
    ("plain", "steady"),
    ("edge", "steady"),
    ("body", "steady"),
)


def experiment(profile):
    def scope(voice, tag):
        if tag not in PROFILES or voice.identity != profile.source:
            raise ValueError("invalid correction")

        def apply(mode, *args, **kwargs):
            if mode != "edges":
                raise ValueError("unexpected cadence control")
            return profile.adjust(tag, *args, **kwargs)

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
    p.add_argument("--out", type=Path, default=Path("reports/voice_tint.json"))
    a = p.parse_args()
    model = Tint.load(a.profile, SOURCE)
    if model is None:
        raise ValueError("incompatible spectral weights")
    run(
        a,
        prompts=list(board()),
        expected=SIGNATURE,
        modes=MODES,
        pairs=PAIRS,
        scope=experiment(model),
        fingerprint={
            "tint": digest(a.profile),
            "profiles": {k: list(v) for k, v in PROFILES.items()},
        },
    )


if __name__ == "__main__":
    main()
