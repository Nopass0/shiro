"""Contrast learned Russian stop corrections and hidden centroids with no changes."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.voice_clock import digest
from bench.voice_groups import run
from bench.voice_velar_board import SIGNATURE, board
from bench.voice_velar_profile import Velar
from shira.mel_emphasis import SOURCE

MODES = dict.fromkeys(
    ("plain", "mean", "learned", "transfer"), ("clear", False, False, "narrow")
)
PAIRS = (
    ("plain", "mean"),
    ("plain", "learned"),
    ("mean", "learned"),
    ("plain", "transfer"),
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_velar.json"))
    a = p.parse_args()
    profile = Velar.load(a.profile, SOURCE)
    if profile is None:
        raise ValueError("incompatible velar weights")
    run(
        a,
        prompts=list(board()),
        expected=SIGNATURE,
        modes=MODES,
        pairs=PAIRS,
        scope=profile.use,
        fingerprint={"velar": digest(a.profile)},
    )


if __name__ == "__main__":
    main()
