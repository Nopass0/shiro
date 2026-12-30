"""Paired transfer check of the released narrow onset and cluster controls."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.voice_endings import signature
from bench.voice_groups import run
from bench.voice_switch_board import SIGNATURE, board
from shira.mel_sampler import DesktopVoice

MODES = {
    "plain": (False, False, False, False),
    "aligned": ("clear", False, False, "narrow"),
}


def prompts():
    all_prompts = list(board())
    if signature(all_prompts) != SIGNATURE:
        raise ValueError("changed switch board")
    return [p for p in all_prompts if p[0] not in ("sigh", "giggle", "quoted")]


def main():
    from inspect import signature as arguments

    options = arguments(DesktopVoice).parameters
    if any(
        options[k].default != x
        for k, x in zip(
            ("groups", "cadence", "pacing", "entry"), MODES["aligned"], strict=True
        )
    ):
        raise ValueError("release defaults do not match the test arm")
    prompts0 = prompts()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--asr", type=Path, default=Path(".local/models"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--audio", action="store_true")
    p.add_argument("--resume", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("reports/voice_switch.json"))
    run(
        p.parse_args(),
        prompts=prompts0,
        expected=signature(prompts0),
        modes=MODES,
        pairs=(("plain", "aligned"),),
    )


if __name__ == "__main__":
    main()
