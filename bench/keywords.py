"""Rolling keyword test with leading/trailing silence, separate from clip scores."""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from bench.fleurs import recordings
from scripts.sound_data import ROOT
from shira.acoustic import COMMANDS, Activity, Spotter


def test(path):
    m = Spotter(path)
    v = Activity(Path(".local/models/vad.onnx"))
    rows = []
    times = []

    def run(label, pcm, source):
        m.reset()
        v.reset()
        buf = np.pad(pcm, (3200, 9600))
        pad = np.pad(buf, (0, (-len(buf)) % 1600))
        pred = []
        for i in range(0, len(pad), 1600):
            t = time.perf_counter()
            k, prob = m.push(pad[i : i + 1600])
            times.append(1000 * (time.perf_counter() - t))
            if k != 0 and prob >= 0.5:
                pred.append([int(i / 16 + 100), k, round(prob, 4)])
        quiet = 0
        trigger = -1
        for i in range(0, len(pad) - 512, 512):
            quiet = quiet + 1 if v.probability(pad[i : i + 512]) > 0.58 else 0
            if quiet >= 3:
                trigger = round((i + 512) / 16.0)
                break
        rows.append([source, label, trigger, pred])

    for f in sorted(Path("data/raw/speech/ru").glob("*/*.wav")):
        if f.name[:10] not in ("2023-06-23", "2023-06-26"):
            continue
        label = COMMANDS.index(f.parent.name) if f.parent.name in COMMANDS else 0
        run(label, sf.read(f, dtype="int16")[0], "isolated")
    for i, (_, _, pcm) in enumerate(recordings()):
        if i % 8 == 0:
            run(0, pcm, "fleurs")
    from scipy.signal import resample_poly

    for f in sorted(ROOT.glob("5-*.wav")):
        x, hz = sf.read(f, dtype="float32")
        wav = resample_poly(x, 160, 441)
        run(0, np.clip(wav * 32768, -32767, 32767).astype(np.int16), "ambient")
    out = {}
    for threshold in (0.70, 0.8, 0.88, 0.92, 0.95, 0.97, 0.98, 0.99):
        for count in (1, 2):
            actual = []
            delays = []
            for source, label, voice, preds in rows:
                acc = [(t, k) for t, k, p in preds if p >= threshold]
                found = [(t, k) for t, k in acc if count == 1 or (t - 100, k) in acc]
                false = any(k == 1 for _, k in found)
                if false and label == 1:
                    delays.append(min(t for t, k in found if k == 1) - 200)
                best = found[0][1] if found else 0
                actual.append(
                    [
                        label,
                        best,
                        int(false),
                        int(voice != -1),
                        int(source == "isolated"),
                    ]
                )
            a = np.asarray(actual)
            y, z, stop, voiced, isolated = a.T
            out[str(threshold) + "x" + str(count)] = dict(
                stop_hits=int(stop[y == 1].sum()),
                stop_n=int((y == 1).sum()),
                false_stop=int(stop[y != 1].sum()),
                stop_ms_from_file_start=float(np.median(delays)) if delays else None,
                hit=int((z[y != 0] == y[y != 0]).sum()),
                n=int((y != 0).sum()),
                false_cmd=int((z[y == 0] > 0).sum()),
                negative=int((y == 0).sum()),
                vad_detected=int(voiced[y != 0].sum()),
            )
    report = dict(
        model=path.stem,
        clips=len(rows),
        keyword_window_p50_ms=float(np.median(times)),
        keyword_window_p95_ms=float(np.percentile(times, 95)),
        thresholds=out,
    )
    dest = path.parent / "rolling.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(dest, out["0.95x2"], out["0.92x1"], flush=True)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        test(Path(name))
