"""Local experiment: preserve existing quiet, non-tonal PCM patches inside pauses.

Single-channel 24 kHz, whole utterances only. The experiment never adds a new
event, makes a new pause or attempts to infer whether somebody took a breath.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import signal

from bench.voice_breath import ACCENT, MODEL, PROMPTS, Project, examples, medians
from bench.voice_harmonics import quiet_gaps
from bench.voice_quality import _db, _q, _runs

SR = 24000
HOP = 240
# Symmetric 129-tap band pass, aligned by construction. Ignore any LF rumble.
FIR = signal.firwin(129, (400, 6500), fs=SR, pass_zero=False).astype("f4")


def contour(x, limit_db=6):
    """Return PCM, diagnostics per gap and positions of adjusted samples."""
    x = np.asarray(x, np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or np.max(abs(x)) > 4:
        raise ValueError("expected mono normalized PCM")
    if not 0 <= limit_db <= 6:
        raise ValueError("invalid gain ceiling")
    y = x.copy()
    changed = np.zeros(len(x), bool)
    n = len(x) // HOP
    rows = []
    if n < 40:
        return y, rows, changed
    frames = x[: n * HOP].reshape(n, HOP)
    power = (frames**2).mean(1)
    ref = float(np.percentile(power, 90))
    if ref < 1e-9:
        return y, rows, changed
    db = _db(power / ref)
    for i, j in quiet_gaps(db):
        if j - i < 15 or j - i > 70:
            continue
        t = np.arange(i + 3, j - 3)
        a, b = int(t[0] * HOP), int((t[-1] + 1) * HOP)
        band = np.convolve(x[a - 64 : b + 64], FIR, mode="valid").reshape(-1, HOP)
        band_db = _db((band**2).mean(1) / ref)
        base = {
            "duration_ms": (j - i) * 10,
            "full_db": _q(db[t]),
            "pass_db": _q(band_db),
            "p90_db": _q(band_db, 90),
            "changed_ms": 0,
            "original_db": None,
            "after_db": None,
            "delta_db": None,
            "max_db": None,
        }
        rows.append(base)
        if not limit_db or np.max(db[t]) > -26 or np.percentile(band_db, 90) > -39:
            continue
        # Use a narrow band only if there is a local, nonstationary patch.
        p = abs(np.fft.rfft(frames[t] * np.hanning(HOP))) ** 2
        s = p[:, 4:65]
        flat = _db(s).mean(1) - _db(s.mean(1))
        peak = _db(s.max(1) / np.maximum(s.sum(1), 1e-14))
        high = _db(p[:, 40:100].sum(1) / np.maximum(p[:, 4:100].sum(1), 1e-14))
        good = (
            (band_db > -57)
            & (band_db < -39)
            & (flat > -15)
            & (peak < -4.5)
            & (high < -4)
        )
        fits = []
        for start, stop in _runs(good):
            if stop - start < 5 or not start or stop == len(t):
                continue
            left = min(band_db[:start])
            right = min(band_db[stop:])
            q = float(np.percentile(band_db[start:stop], 90))
            if q - max(left, right) < 6:
                continue
            fits.append((q, start, stop))
        if not fits:
            continue
        q, start, stop = max(fits)
        lift = min(limit_db, -42 - q, -38 - float(np.max(band_db[start:stop])))
        if lift < 0.5:
            continue
        pos = slice(a + start * HOP, a + stop * HOP)
        source = band[start:stop].ravel()
        # One raised patch at most. First and last 20 ms are cosine tapers.
        taper = np.ones(len(source), np.float32)
        taper[:480] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 480))
        taper[-480:] = taper[:480][::-1]
        delta = source * taper * np.float32(10 ** (lift / 20) - 1)
        if abs(x[pos] + delta).max() > min(0.8, 0.16 * np.sqrt(ref)):
            continue
        y[pos] += delta
        changed[pos] = True
        new = np.convolve(y[a - 64 : b + 64], FIR, mode="valid").reshape(-1, HOP)
        after = _db((new**2).mean(1) / ref)[start:stop]
        before = band_db[start:stop]
        base.update(
            changed_ms=int((stop - start) * 10),
            original_db=_q(before),
            after_db=_q(after),
            delta_db=_q(after - before),
            max_db=_q(after, 100),
        )
    return y, rows, changed


def additional():
    from bench.voice_delivery import utterances
    from bench.voice_noise import _both
    from shira.mel import Synth, segment
    from shira.mel_sampler import interpretation
    from shira.pronounce import Pronouncer

    synth = Synth(
        "runs/mel",
        model=MODEL,
        threads=1,
        accent=ACCENT,
        steps=4,
        temperature=0.72,
        rate=1.09,
        schedule=1,
    )
    front = Pronouncer(ACCENT)
    for i, text in enumerate(_both()):
        rng = np.random.default_rng(920 + i)
        raw = [
            synth.sentence(s, "neutral", rng, lambda: False)
            for s in segment(front.stress(text))
        ]
        yield (
            "both",
            i,
            text,
            np.concatenate([z for mel in raw for z in synth.voc.stream(mel)]),
        )
    synth.settings.update(
        controls=interpretation("neutral", 0, None, "playful")[1], acting_gain=1.0
    )
    for dataset in ("listen", "standard_playful"):
        for i, (value, text, start) in enumerate(utterances(dataset)):
            mel = synth.sentence(
                text, "playful", np.random.default_rng(start), lambda: False
            )
            x = (
                np.floor(
                    np.clip(synth.voc.render(mel) * 1.58, -1, 32767 / 32768) * 32768
                ).astype("f4")
                / 32768
            )
            yield dataset, i, value, x


def audit(cache, report):
    """Check the chosen PCM regions against an independent VITS alignment."""
    from bench.voice_breath import Clip, align, masks
    from shira.pronounce import Pronouncer
    from shira.ru_front import RussianFront

    if report.exists():
        raise FileExistsError(report)
    samples = examples(cache, Project(), include_teacher=False, sound=False)
    front = Pronouncer(ACCENT)
    second = RussianFront(ACCENT)
    for group, index, text, x in additional():
        prompt = (front if group == "both" else second).stress(text)
        samples.append(Clip(group, index, prompt, np.empty((0, 100)), x))
    marked = []
    for c in samples:
        _, _, mask = contour(c.audio)
        if mask.any():
            marked.append((c, mask))
    align([c for c, _ in marked])
    result = []
    for c, mask in marked:
        n = int(c.timing.sum())
        vowels, fricatives, positions, _ = masks(c.text, c.timing, n)
        for i, j in _runs(mask):
            # Include both frame centers around either edge in the safety audit.
            frames = np.arange(max(0, i // 256), min(n, (j + 255) // 256 + 1))
            result.append(
                {
                    "group": c.group,
                    "index": c.index,
                    "fit": round(c.fit, 4),
                    "frames": len(frames),
                    "vowel_overlaps": int(vowels[frames].sum()),
                    "fricative_overlaps": int(fricatives[frames].sum()),
                    "near_punctuation": int(positions[frames].sum()),
                }
            )
    with report.open("x", encoding="utf8") as f:
        json.dump({"regions": result}, f, indent=2, allow_nan=False)
        f.write("\n")


def compare(cache, report):
    from bench.voice_noise import Judge

    if report.exists():
        raise FileExistsError(report)
    judge = Judge()
    samples = examples(cache, Project(), matched=True)
    groups = {}

    def review(group, index, value, pcm):
        entry = groups.setdefault(
            group,
            {"gaps": [], "clips": 0, "changes": 0, "recognition": [], "timing": []},
        )
        start = time.process_time_ns()
        out, rows, mask = contour(pcm, limit_db=6 if value else 0)
        entry["timing"].append((time.process_time_ns() - start) / 1e6)
        entry["clips"] += 1
        entry["gaps"].extend(rows)
        if mask.any():
            entry["changes"] += 1
            assert np.array_equal(out[~mask], pcm[~mask])
            before, after = [judge.score(index, value, v) for v in (pcm, out)]
            entry["recognition"].append(
                {
                    "original": before["errors"],
                    "after": after["errors"],
                    "words": before["words"],
                    "hnr_change_db": after["hnr_db"] - before["hnr_db"],
                }
            )

    for c in samples:
        text = PROMPTS[c.index] if c.group in {"neutral", "playful"} else None
        review(c.group, c.index, text, c.audio)
    for row in additional():
        review(*row)
    tables = {}
    for key, entry in groups.items():
        rows = entry["gaps"]
        changed = [r for r in rows if r["changed_ms"]]
        scores = entry["recognition"]
        summary = {
            "clips": entry["clips"],
            "gaps": len(rows),
            "modified_clips": entry["changes"],
            "modified_gaps": len(changed),
            "timing_median_ms": _q(entry["timing"]),
            "original_medians": medians(rows),
            "modified_medians": medians(changed),
            "affected_words": sum(r["words"] for r in scores),
            "errors_before": sum(r["original"] for r in scores),
            "errors_after": sum(r["after"] for r in scores),
            "hnr_change_db": _q([r["hnr_change_db"] for r in scores]),
        }
        tables[key] = summary
        print(
            key,
            entry["clips"],
            len(rows),
            len(changed),
            summary["errors_before"],
            summary["errors_after"],
            flush=True,
        )
    with report.open("x", encoding="utf8") as f:
        json.dump(tables, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    (audit if args.audit else compare)(args.cache, args.report)
