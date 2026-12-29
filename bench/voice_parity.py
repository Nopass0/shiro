"""Isolate mel odd/even bias and clock-locked acoustic modulation at 46.875 Hz."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from bench.voice_breath import Project, differences, examples, medians
from bench.voice_harmonics import MelBank
from bench.voice_quality import _db, measure

DB = np.float32(20 / np.log(10))
BANK = MelBank()
BANDS = (
    (110, 375),
    (375, 700),
    (700, 1200),
    (1200, 1800),
    (1800, 2400),
    (2400, 4000),
    (4000, 8000),
)


def voiced(mel):
    p = BANK.power(mel)
    total = np.maximum(p.sum(1), 1e-12)
    db = _db(total)
    return (db > np.percentile(db, 90) - 13) & (p[:, BANK.low].sum(1) > 0.5 * total)


def estimate(mel, mask):
    """If m[t] contains (-1)^t b, its centered second difference contains 2 b."""
    n = min(len(mel), len(mask))
    selected = np.flatnonzero(mask[: n - 2] & mask[1 : n - 1] & mask[2:n]) + 1
    if len(selected) < 8:
        return None
    d = mel[selected] - 0.5 * (mel[selected - 1] + mel[selected + 1])
    return 0.5 * np.mean(d * (1 - 2 * (selected[:, None] % 2)), axis=0).astype("f4")


def remove(mel, bias, offset=0, scale=1.0):
    x = np.asarray(mel, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    if (
        x.ndim != 2
        or x.shape[1] != 100
        or not len(x)
        or b.shape != (100,)
        or not np.isfinite(x).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("invalid log mel or bias")
    if not -1 <= scale <= 1.5:
        raise ValueError("invalid correction scale")
    out = x.copy()
    z = b * np.float32(scale)
    out[offset % 2 :: 2] -= z
    out[1 - offset % 2 :: 2] += z
    return out


def calibration():
    profiles = []
    for group in ("m46neutral", "m46playful"):
        for i in range(6):
            p = Path("runs/audio") / f"{group}{i}.npy"
            mel = np.load(p, allow_pickle=False)
            profiles.append(estimate(mel, voiced(mel)))
    return np.stack(profiles)


def coherent(audio, mask):
    """Coherent AM in log subband power using a waveform STFT, not Vocos mel."""
    x = np.asarray(audio, np.float32)
    n = min(len(x) // 256, len(mask)) // 4
    if not n:
        return None
    live = mask[: 4 * n].reshape(-1, 4).all(1)
    if live.sum() < 2:
        return None
    a = np.pad(x, (160, 224), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(a, 384)[::64][: n * 16]
    sp = abs(fft.rfft(frames * np.hanning(384), n=512, workers=1)) ** 2
    f = fft.rfftfreq(512, 1 / 24000)
    level = np.stack(
        [_db(sp[:, (f >= lo) & (f < hi)].sum(1)) for lo, hi in BANDS], axis=1
    )
    variation = level - ndimage.gaussian_filter1d(level, 4, axis=0)
    z = variation.reshape(n, 16, -1)[live].mean(0)
    # 16 non-overlapping positions per 4-frame cycle. Bin 2 is 46.875 Hz.
    v = fft.rfft(z, axis=0)[1:4] / 8
    return np.concatenate([v.real, v.imag], axis=1)


def agreement(vectors):
    x = np.asarray(vectors)
    y = x / np.maximum(np.linalg.norm(x, axis=1)[:, None], 1e-12)
    if len(y) < 2:
        return None
    return round(float(np.mean((y @ y.T)[np.tril_indices(len(y), -1)])), 4)


def rms(x):
    return round(float(np.sqrt(np.mean(x * x))), 5)


def describe(items):
    raw = np.stack([t[0] for t in items])
    remel = np.stack([t[1] for t in items])
    pcm = np.stack([t[2] for t in items])
    out = {"count": len(raw)}
    for key, index in (("body", BANK.body), ("hf", BANK.hf), ("air", BANK.air)):
        for kind, data in (("mel", raw), ("reanalysis", remel)):
            v = data[:, index] * DB
            out[f"{kind}_{key}_db"] = rms(v.mean(0))
            out[f"{kind}_{key}_coherence"] = agreement(v)
    for k, f in enumerate(("23", "46", "70")):
        a = pcm[:, k]
        out[f"pcm_{f}_db"] = round(rms(a.mean(0)) * np.sqrt(2), 5)
        out[f"pcm_{f}_coherence"] = agreement(a)
    return out


def compare(cache, output, matched=False):
    p = Project()
    ref = calibration()
    bias = ref.mean(0)
    records = examples(cache, p, matched=matched)
    samples = {}
    quality = {}
    for c in records:
        if c.group == "sound_copy":
            continue
        mask = voiced(c.mel)
        variants = {"": 0}
        if c.group in ("neutral", "playful"):
            variants.update(correct=1, wrong=-1)
        for suffix, scale in variants.items():
            mel = remove(c.mel, bias, scale=scale) if scale else c.mel
            x = p.render(mel) if scale else c.audio
            name = c.group + ("_" + suffix if suffix else "")
            triple = (
                estimate(mel, mask),
                estimate(p.analyze(x), mask),
                coherent(x, mask),
            )
            if all(t is not None for t in triple):
                samples.setdefault(name, []).append(triple)
            if c.group in ("neutral", "playful"):
                r = measure(x)
                row = {
                    "index": c.index,
                    **{
                        k: r[k]
                        for k in (
                            "hnr_db",
                            "hnr_p10_db",
                            "weak_core_pct",
                            "interharmonic_db",
                            "cepstral_peak_db",
                            "f0_hz",
                            "span_st",
                            "vowel_hf_floor_db",
                            "vowel_2_4k_db",
                            "vowel_8_12k_db",
                        )
                    },
                }
                quality.setdefault(name, []).append(row)
    out = {
        "mel_frame_hz": 93.75,
        "reference_count": len(ref),
        "ref_body_cosines": [
            agreement(z[:, BANK.body]) for z in (ref[:6], ref[6:], ref)
        ],
        "template_db": rms(bias * DB),
        "groups": {},
    }
    for name, items in samples.items():
        result = describe(items)
        if name in quality:
            rows = quality[name]
            result["medians"] = medians(rows)
            if "_" in name:
                result["paired_change"] = differences(
                    quality[name.split("_")[0]], rows, list(result["medians"])
                )
        out["groups"][name] = result
        print(
            name,
            result["count"],
            *[
                result[k]
                for k in (
                    "mel_body_db",
                    "mel_body_coherence",
                    "reanalysis_body_db",
                    "reanalysis_body_coherence",
                    "pcm_23_db",
                    "pcm_46_db",
                    "pcm_70_db",
                    "pcm_46_coherence",
                )
            ],
            flush=True,
        )
    with output.open("x", encoding="utf8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--matched", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    compare(args.cache, args.report, args.matched)
