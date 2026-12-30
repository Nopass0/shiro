"""Feed ONLY scheduled near-end speech to the full Rust audio loop.

The script has no action trace, privileged coordinates, movement schedule,
reply text or direct access to the client. All printed audio is synthetic.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.race_speech import speaker, synth
from bench.room import onset

CASES = {
    "mixed": (
        (560, "Какая цель?"),
        (3152, "Дальше жёлтый плюс."),
        (6736, "Сколько осталось?"),
        (9936, "Дальше красное кольцо."),
        (13360, "Стоп!"),
    ),
    "slow": (
        (576, "Это красный плюс."),
        (4208, "Теперь алое кольцо."),
        (7856, "Сколько прыжков?"),
        (10864, "Стоп!"),
    ),
}


def run(folder, piper, online):
    folder.mkdir(exist_ok=True, parents=True)
    net = speaker(piper, "denis", online)
    for case, items in CASES.items():
        mic = np.zeros((items[-1][0] + 2560) * 16, "<i2")
        details = []
        for t0, q in items:
            x = synth(net, q)
            assert not np.any(mic[t0 * 16 :])
            mic[t0 * 16 : t0 * 16 + len(x)] = (
                (x.astype(float) * 0.69).round().astype("<i2")
            )
            details.append(
                {
                    "text": q,
                    "start_ms": t0,
                    "onset_ms": t0 + onset(x) / 16,
                    "offset_ms": t0 + (len(x) - onset(x[::-1])) / 16,
                    "end_ms": t0 + len(x) / 16,
                }
            )
        data = mic.tobytes()
        assert len(data) % 256 == 0 and len(data) <= 18 * 32000
        (folder / f"{case}.pcm").write_bytes(data)
        (folder / f"{case}.json").write_text(
            json.dumps(
                {
                    "voice": "denis",
                    "rate": 1.0,
                    "scenario": case,
                    "items": details,
                    "hash": sha256(data).hexdigest(),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--piper", type=Path, default=Path("data/raw/piper"))
    p.add_argument("--out", type=Path, default=Path("runs/beacon-audio"))
    p.add_argument("--online", action="store_true")
    args = p.parse_args()
    run(args.out, args.piper, args.online)
