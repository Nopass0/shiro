"""Paired development trials of learned duration tails using the desktop voice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.voice_noise import Judge, _both, _listen, aggregate
from shira.mel import Synth, segment
from shira.mel_sampler import interpretation
from shira.ru_front import RussianFront


def run(args):
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    judge = Judge()
    front = RussianFront(Path(".local/models/accent.bin"))
    for file in args.model:
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        net = Synth(
            args.vocos,
            model=file,
            front=front,
            threads=1,
            steps=args.steps,
            temperature=args.temp,
            rate=args.rate,
        )
        for style in args.style:
            prompts = _both() + _listen()
            _, ctrl = interpretation("neutral", 0, None, style)
            gain = args.gain if style == "playful" else 1.0
            net.settings.update(controls=ctrl, acting_gain=gain)
            for phrasing in args.phrasing:
                fname = dest / f"{file.parent.name}-{file.stem}-{style}-{phrasing}.json"
                if fname.is_file():
                    continue
                rows = []
                net.settings.update(phrasing=phrasing)
                for i, text in enumerate(prompts):
                    value = net.front.stress(text)
                    rng = np.random.default_rng(
                        int.from_bytes(
                            hashlib.blake2b(
                                (style + "/" + value).encode(), digest_size=8
                            ).digest(),
                            "big",
                        )
                    )
                    parts = []
                    for s in segment(value):
                        mel = net.sentence(s, style, rng, lambda: False)
                        parts.extend(net.voc.stream(mel))
                    pcm = np.concatenate(parts)
                    row = judge.score(i, text, pcm)
                    row["duration"] = round(len(pcm) / 24000, 4)
                    rows.append(row)
                summary = aggregate(rows)
                summary["seconds"] = round(sum(r["duration"] for r in rows), 4)
                result = {
                    "sha256": digest,
                    "style": style,
                    "steps": args.steps,
                    "temperature": args.temp,
                    "rate": args.rate,
                    "gain": gain,
                    "phrasing": phrasing,
                    "summary": summary,
                    "rows": rows,
                }
                fname.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
                print(
                    fname.name,
                    *[
                        summary[k]
                        for k in (
                            "errors",
                            "words",
                            "timbre",
                            "hnr_db",
                            "pause_pct",
                            "seconds",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, nargs="+", required=True)
    p.add_argument("--vocos", type=Path, default=Path("runs/mel"))
    p.add_argument("--output", type=Path, default=Path("runs/phrasing"))
    p.add_argument("--style", nargs="+", default=["playful", "neutral"])
    p.add_argument("--phrasing", type=float, nargs="+", default=[0.0, 0.65, 1.0])
    p.add_argument("--rate", type=float, default=1.09)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--temp", type=float, default=0.72)
    p.add_argument("--gain", type=float, default=0.6)
    run(p.parse_args())
