"""Compare two onset controls and a repeated-consonant boundary in isolation."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.voice_entry_board import SIGNATURE, board
from bench.voice_groups import run

MODES = {
    "plain": (False, False, False, False),
    "prior": (False, False, False, "prior"),
    "aligned": (False, False, False, True),
}
PAIRS = (("plain", "aligned"), ("plain", "prior"), ("prior", "aligned"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_entry.json"))
    run(
        p.parse_args(),
        prompts=list(board()),
        expected=SIGNATURE,
        modes=MODES,
        pairs=PAIRS,
    )


if __name__ == "__main__":
    main()
