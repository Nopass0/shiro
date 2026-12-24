"""Natural events from ESC-10, CC BY, open categories and restricted top score."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from scripts.sound_data import ROOT
from shira.hearing import Listener
from shira.ocr import session

GROUPS = {
    "dog": [69, 70, 71, 72, 73, 75],
    "rain": [283, 284, 285],
    "crying_baby": [19, 20],
    "clock_tick": [400, 401, 402],
    "rooster": [94, 96],
    "sneezing": [44],
    "chainsaw": [341],
    "helicopter": [333],
    "crackling_fire": [292, 293],
    "sea_waves": [288, 289],
}


def extract(dest=Path("data/cache/events.npz")):
    listener = Listener(Path(".local/models"), 1)
    vad = session(".local/models/vad.onnx", 1)
    names = list(GROUPS)
    rows = []
    ms = []
    vadms = []
    start = time.perf_counter()
    for row in csv.DictReader((ROOT / "index.csv").open()):
        x, rate = sf.read(ROOT / row["filename"], dtype="float32")
        x = resample_poly(x, 160, 441).astype(np.float32)
        assert rate == 44100 and len(x) == 80000
        t = time.perf_counter()
        pred = listener.events.run(["output_0"], {"waveform": x})[0]
        ms.append(1000 * (time.perf_counter() - t))
        s = np.zeros((2, 1, 128), np.float32)
        xx = np.pad(x, (64, 0))
        probs = []
        t = time.perf_counter()
        for i in range(0, len(x) - 511, 512):
            p, s = vad.run(
                None,
                {
                    "input": xx[i : i + 576][None],
                    "state": s,
                    "sr": np.array(16000, dtype=np.int64),
                },
            )
            probs.append(p.item())
        vadms.append((time.perf_counter() - t) * 1000 / len(probs))
        rows.append((names.index(row["category"]), int(row["fold"]), pred, probs))
        if len(rows) % 40 == 0:
            print(
                "events", len(rows), round(time.perf_counter() - start, 1), flush=True
            )
    a, b, c, d = map(np.asarray, zip(*rows))
    np.savez(dest, target=a, fold=b, pred=c, probs=d, inference=ms, vadms=vadms)


def scores(fold=None, src=Path("data/cache/events.npz")):
    names = list(GROUPS)
    with np.load(src) as z:
        use = (z["fold"] == fold) if fold else np.ones(len(z["fold"]), bool)
        y = z["target"][use]
        avg = z["pred"][use].mean(1)
        pred = avg.argmax(-1)
        groups = np.stack([avg[:, ids].max(1) for ids in GROUPS.values()], -1)
        known = groups.argmax(-1)
        top3 = avg.argsort(-1)[:, -3:]
        open1 = np.array([j in GROUPS[names[i]] for i, j in zip(y, pred)])
        open3 = np.array(
            [any(v in GROUPS[names[i]] for v in j) for i, j in zip(y, top3)]
        )
        confidence = avg.max(-1) > 0.25
        pr = z["probs"][use]
        triggers = {
            str(n): int(
                (np.lib.stride_tricks.sliding_window_view(pr, n, axis=1) > 0.58)
                .all(-1)
                .any(-1)
                .sum()
            )
            for n in (1, 2, 3, 4, 5, 6)
        }
        rep = dict(
            dataset="ESC-10",
            fold=fold,
            n=len(y),
            seconds=len(y) * 5,
            open_521_top1=int(open1.sum()),
            open_521_top3=int(open3.sum()),
            closed_10=int((known == y).sum()),
            open_confident=dict(
                threshold=0.25,
                n=int(confidence.sum()),
                correct=int((open1 & confidence).sum()),
            ),
            potential_false_voice_starts=triggers,
            p50_ms_per_clip=float(np.median(z["inference"][use])),
            vad_ms_32=float(np.median(z["vadms"][use])),
            by_event={
                k: [
                    int(open1[y == i].sum()),
                    int(open3[y == i].sum()),
                    int(((known == y) & (y == i)).sum()),
                    int((y == i).sum()),
                ]
                for i, k in enumerate(names)
            },
        )
    return rep


if __name__ == "__main__":
    extract()
    rep = scores()
    print(rep)
    Path("reports/events.json").write_text(json.dumps(rep, indent=2) + "\n")
