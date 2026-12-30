"""Verify phase-preserving consonant and vowel timing on the second board."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.voice_groups import run
from bench.voice_sync_board import SIGNATURE, board

MODES = {
    "plain": (False, False, False),
    "groups": (True, False, False),
    "aligned": ("aligned", False, False),
}
PAIRS = (("plain", "aligned"), ("plain", "groups"), ("groups", "aligned"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_sync.json"))
    run(
        p.parse_args(),
        prompts=list(board()),
        expected=SIGNATURE,
        modes=MODES,
        pairs=PAIRS,
    )


if __name__ == "__main__":
    main()
