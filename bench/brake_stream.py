"""Packet replay of old and new KWS paths, independent of the ASR transcript."""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.brake_data import piper
from bench.duplex import onset
from bench.far_audio import dataset, pcm
from bench.preview_rows import NAMES, PACKET, streams
from bench.turns import ENV
from shira.brake import Brake
from shira.duplex import Front


def recordings(source, parts):
    if "test" in parts:
        yield from dataset(source / "golos.parquet")
    if rest := (set(parts) - {"test"}):
        import pyarrow.parquet as pq
        import soundfile as sf

        from scripts.golos_stop import checked

        for part in sorted(rest):
            f = pq.ParquetFile(checked(source, part))
            for batch in f.iter_batches(
                batch_size=32, columns=["audio", "transcription"], use_threads=False
            ):
                for row in batch.to_pylist():
                    wave, rate = sf.read(
                        io.BytesIO(row["audio"]["bytes"]), dtype="float32"
                    )
                    if rate != 16000:
                        raise ValueError(rate)
                    yield row["transcription"].lower(), pcm(wave)


def cases(a):
    if a.golos:
        for text, x in recordings(a.root, a.golos):
            words = re.findall("[а-яё]+", text)
            if set(words) & {"стоп", "стой"}:
                label = (
                    "target"
                    if len(words) <= 2 and words[-1] in ("стоп", "стой")
                    else "mentioned"
                )
            elif set(words) & {"хватит", "прекрати", "останови", "отмена"}:
                label = "other_cancel"
            else:
                label = "background"
            yield (
                label,
                label == "target",
                None,
                np.pad(x, (5120, 8192 + (-len(x)) % PACKET)),
                None,
            )
        return
    index = NAMES.index(a.split)
    root = a.root / NAMES[index]
    info = json.loads((root / "index.json").read_text(encoding="utf-8"))
    for row, (k, _, x) in zip(info, piper(a.root, index), strict=True):
        label = ["other", "stop", "stoy"][row["label"]]
        yield (
            "tts_" + label,
            bool(k),
            5120 + onset(x),
            np.pad(x, (5120, 8192 + (-len(x)) % PACKET)),
            None,
        )
    if a.synthetic:
        return
    for i, k, kind, env, first, last, mic, ref in streams(index):
        label = kind if k != 1 else "stoy_" + ENV[env]
        yield "mic_" + label, k == 1, first, mic, ref if env else None


def replay(front, brake, mic, ref, seen, limit):
    # Shadow only. Do not influence the voice activity detector, first-keyword
    # gate or baseline path. Never use the oracle speech interval for a decision.
    front.reset()
    brake.reset()
    seen.clear()
    voice = False
    new = None
    old = None
    peaks = -100.0
    paid = 0
    for offset in range(0, len(mic), PACKET):
        active = front.active
        end = offset + PACKET
        front.packet(
            mic[offset:end],
            None if ref is None else ref[offset:end],
            playing=ref is not None,
        )
        voice = voice or front.active
        if old is None and seen:
            old = end
        if active and not front.active:
            brake.reset()
            continue
        if new is not None or not front.ring["mic"] or front.duration > limit:
            continue
        start = time.process_time_ns()
        value = brake.step(front.ring["mic"][-1])
        gate = active and front.active and front.echo_ttl == 0
        if brake.trigger(value, gate):
            new = end
        paid += time.process_time_ns() - start
        if gate:
            peaks = max(peaks, value)
    return old, new, voice, paid, peaks


def stats(rows):
    result = {
        "clips": len(rows),
        "active": sum(r[2] for r in rows),
        "audio_sec": round(sum(r[3] for r in rows) / 16000, 3),
    }
    result["extra_cpu_ms_per_second"] = round(
        sum(r[4] for r in rows) / 1e6 / result["audio_sec"], 3
    )
    for pred, ix in (("legacy", 0), ("brake", 1), ("union", None)):
        found = []
        lags = []
        for r in rows:
            when = (
                min((z for z in r[:2] if z is not None), default=None)
                if ix is None
                else r[ix]
            )
            if when is not None:
                found.append(when)
                if r[5] is not None and r[5] >= 0 and r[6]:
                    lags.append((when - r[5]) / 16)
        result[pred] = {"fires": len(found)}
        if lags:
            result[pred]["ms_from_first_sound_p10_p50_p90"] = (
                np.percentile(lags, [10, 50, 90]).round(2).tolist()
            )
            result[pred]["before_sound"] = int(sum(z < 0 for z in lags))
    same = [(r[0] - r[1]) / 16 for r in rows if r[0] is not None and r[1] is not None]
    if same:
        result["common"] = {
            "n": len(same),
            "brake_faster": sum(q > 0 for q in same),
            "median_gain_ms": float(np.median(same)),
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("runs/phrases/winbase"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--split", choices=NAMES, default="test")
    p.add_argument(
        "--golos", nargs="+", choices=["dev", "test", "train0", "train1", "train2"]
    )
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--synthetic", action="store_true")
    a = p.parse_args()
    seen = []
    front = Front(
        a.base,
        a.models,
        lambda e: seen.append(1) if e["event"] == "stop" else None,
        lambda *_: None,
        lambda *_: None,
    )
    front.preview = front.gain = None
    brake = Brake(a.model)
    start = time.perf_counter()
    data = []
    counts = Counter()
    for i, (label, target, on, mic, ref) in enumerate(cases(a)):
        old, new, voice, extra, _peak = replay(front, brake, mic, ref, seen, a.limit)
        counts[label] += 1
        data.append((old, new, voice, len(mic), extra, on, target, label))
        if i % 200 == 0:
            print(i, round(time.perf_counter() - start, 2), dict(counts), flush=True)
    report = {
        "set": a.golos or a.split,
        "shadow": True,
        "asr": False,
        "first_active_packets": a.limit,
        "sha256": sha256(a.model.read_bytes()).hexdigest(),
        "cut": brake.cut,
        "hold": brake.hold,
        "groups": {
            label: stats([r for r in data if r[-1] == label])
            for label in sorted(counts)
        },
    }
    for positive in [False, True]:
        group = [r for r in data if r[6] == positive]
        if group:
            report["positives" if positive else "rest"] = stats(group)
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(report.get("positives"), report.get("rest"))


if __name__ == "__main__":
    main()
