"""Independent short replies and expressive switching on frozen cl15."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from bench.voice_endings import signature
from bench.voice_groups import run
from bench.voice_reply_board import SIGNATURE, board
from shira import mel_groups

MODES = {
    "plain": ("clear", False, False, "narrow"),
    "aligned": ("expressive", False, False, "expressive"),
}


@contextmanager
def trial_angry(voice, mode):
    """Reproduce the failed angry arm without enabling it in the client."""
    if mode != "aligned" or voice.groups != "expressive":
        raise ValueError("expected aligned controls")
    original = mel_groups.locate

    def limited(*args, **kwargs):
        return (c for c in original(*args, **kwargs) if c.kind != "send")

    with (
        patch.object(mel_groups, "enabled", lambda *_: True),
        patch.object(mel_groups, "locate", limited),
    ):
        yield


def conditions(delivery):
    items = list(board())
    if signature(items) != SIGNATURE:
        raise ValueError("changed short reply prompts")
    if delivery == "auto":
        prompts = items
    else:
        prompts = [row for row in items if row[0] != "connected"]
    return prompts, dict(MODES), [("plain", "aligned")]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--delivery", choices=("auto", "elated", "angry"), required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    a.work = a.work / a.delivery
    if a.out is None:
        a.out = Path(f"reports/voice_reply_{a.delivery}.json")
    prompts, modes, pairs = conditions(a.delivery)
    run(
        a,
        prompts=prompts,
        expected=signature(prompts),
        modes=modes,
        pairs=pairs,
        delivery=a.delivery,
        scope=trial_angry if a.delivery == "angry" else None,
        fingerprint={
            "trial": "rejected_anger_onset_and_vowel"
            if a.delivery == "angry"
            else "released"
        },
    )


if __name__ == "__main__":
    main()
