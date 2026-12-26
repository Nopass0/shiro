"""Ablate true timing and target style, with independent transcription."""

from __future__ import annotations

import argparse
from itertools import islice
from pathlib import Path

import numpy as np
import soundfile as sf

from scripts.speech_shards import Check, distance, restore, unfold
from shira.language import clean
from shira.mel import Synth, letters, style_target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/ablate"))
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--temp", type=float, nargs="+", default=[0.95, 0.5, 0.25])
    a = p.parse_args()
    voice = Synth(Path("runs/mel"), model=a.model, threads=2, steps=a.steps)
    rows = list(
        islice(
            (
                r
                for path in sorted(Path("runs/pod/shards").glob("*.npz"))
                for r in unfold(path)
                if r["split"] == "valid" and r["length"] <= 512
            ),
            a.n,
        )
    )
    check = Check(Path(".local/models"), 1)
    a.out.mkdir(parents=True, exist_ok=True)
    targets = [clean(r["text"]).replace(" ", "") for r in rows]
    print("text", targets[:2])
    for mode in ["ref", "timed", "free", "plain", "prior"]:
        for temp in a.temp if mode in ("timed", "free") else [a.temp[-1]]:
            waves = []
            stats = []
            rng = np.random.default_rng(920)
            for i, r in enumerate(rows):
                y = restore(r["mel"])
                if mode != "ref":
                    voice.settings["temperature"] = temp
                    voice.settings["steps"] = 0 if mode == "prior" else a.steps
                    voice.settings["controls"] = (
                        style_target(y, letters(r["stress"])[1])
                        if mode in ("timed", "free")
                        else None
                    )
                    d = letters(r["stress"], r["dur"])[2]
                    y = voice.sentence(
                        r["stress"],
                        "neutral",
                        rng,
                        lambda: False,
                        d if mode == "timed" else None,
                    )
                wave = voice.voc.render(y)
                stats.append(
                    (
                        y.std(),
                        np.diff(y, axis=0).std(),
                        np.diff(y, axis=1).std(),
                        wave.std(),
                    )
                )
                waves.append(wave)
                sf.write(a.out / f"{mode}-{temp}-{i}.wav", wave, 24000)
            m = max(map(len, waves))
            hyps = check([np.pad(x, (0, m - len(x))) for x in waves])
            cer = sum(
                distance(t, clean(h).replace(" ", ""))
                for t, h in zip(targets, hyps, strict=True)
            ) / sum(map(len, targets))
            print(
                mode,
                temp,
                round(cer, 4),
                np.mean(stats, 0).round(3),
                hyps[:2],
                flush=True,
            )


if __name__ == "__main__":
    main()
