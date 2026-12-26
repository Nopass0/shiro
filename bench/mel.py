"""Free speech using matched scripts and scoring from the previous voice model."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench.nano import EVAL, UNSEEN, evaluate
from scripts.flow_dataset import PROBE
from shira.mel import SPEECH, Synth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/mel"))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/speech"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--temp", type=float, default=0.84)
    p.add_argument("--schedule", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=1.0)
    p.add_argument("--style", choices=tuple(SPEECH), default="neutral")
    p.add_argument(
        "--split", choices=("eval", "unseen", "probe", "both"), default="eval"
    )
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--seed", type=int, default=920)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    voice = Synth(
        a.root,
        model=a.model,
        threads=a.threads,
        accent=a.accent,
        steps=a.steps,
        temperature=a.temp,
        schedule=a.schedule,
        rate=a.rate,
    )
    scripts = {"eval": EVAL, "unseen": UNSEEN, "probe": PROBE, "both": EVAL + PROBE}
    evaluate(
        voice,
        a.out,
        seed=a.seed,
        texts=scripts[a.split][: a.limit],
        style=a.style,
        stream=True,
    )


if __name__ == "__main__":
    main()
