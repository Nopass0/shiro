"""Estimate Russian question contours and breath-group pauses on original Sound PCM.

Use only exact direct training rows from the frozen cl15 manifest. Exclude a
whole source take used for listening, including its training rows. PCM levels
come before gain normalization for training. No text, audio or identities
are written into the report.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from bench.voice_clock import ROOT, digest
from bench.voice_continuity import levels, mono, pitch_track, runs
from bench.voice_links import save
from shira.mel import letters
from shira.mel_questions import QUERY

ORIGINS = tuple(f"studio-{i}" for i in range(6)) + (
    "pick01",
    "pick02",
    "pick04",
    "flow01",
    "flow02",
    "rus01",
)
DIRECT = "direct/mel00000.npz"
EDGE = re.compile(r"[.,!?](?= )")
MARKS = re.compile(r"[.!?]")
HOP = 256 / 24


def original_records(root, folder):
    from scripts.acoustic_extend import clip
    from scripts.speech_shards import crop

    lookup = {}
    for name in ORIGINS:
        for i in range(
            len(json.loads((folder / f"{name}.json").read_text(encoding="utf-8")))
        ):
            index = hashlib.sha256((name + ":" + str(i)).encode()).hexdigest()[:16]
            lookup[index] = name, i
    expected = json.loads((root / "cl15/report.json").read_text())["shards"][DIRECT]
    path = root / DIRECT
    if digest(path) != expected:
        raise ValueError("direct training data changed")
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(z["manifest"].tobytes())["examples"]
        durations = z["dur"]
    pos = 0
    for row in metadata:
        n = len(row["stress"])
        d = durations[pos : pos + n]
        pos += n
        if row["split"] != "train":
            continue
        name, i = lookup[row["id"]]
        if name == "pick04":
            continue
        audio, t = clip(folder, name, i)
        x = resample_poly(audio.mean(1), 1, 2)
        # Match the original crop on the student's clock, but measure levels
        # on the unamplified signal.
        normalized = x * min(0.82 / np.abs(x).max(), 0.097 / np.sqrt((x**2).mean()))
        a, b = crop(normalized)
        if row["text"] != t or b - a != d.sum():
            raise ValueError("bad reference alignment")
        _, hints, d = letters(row["stress"], d)
        yield (
            name,
            i,
            row["delivery"] or "neutral",
            row["stress"].replace("+", ""),
            d,
            hints,
            mono(x[256 * a : 256 * (b - 1)], 24000),
        )
    if pos != len(durations):
        raise ValueError("invalid timing shard")


def distribution(x):
    data = np.asarray(x, dtype=float)
    finite = data[np.isfinite(data)]
    if not len(finite):
        return {"n": 0}
    quantiles = [10, 25, 50, 75, 90]
    return {
        "n": len(finite),
        "mean": round(float(finite.mean()), 4),
        **{
            f"p{k}": round(float(v), 4)
            for k, v in zip(quantiles, np.percentile(finite, quantiles), strict=True)
        },
    }


def near_silence(level, threshold, centre, low, high):
    """Duration in milliseconds of the quiet run that brackets a marker.

    CTC can spread a punctuation pause over the adjacent phones. Take the
    nearest quiet interval in the local window, favouring the longest one
    only on ties. An unmatched boundary has zero quiet duration.
    """
    windows = runs(level < threshold)
    if not len(windows):
        return 0
    a, b = windows.T * 10
    distance = np.maximum.reduce((a - centre, centre - b, np.zeros(len(a))))
    good = (distance < 90) & (a >= low) & (b <= high) & (b - a >= 30)
    if not good.any():
        return 0
    i = np.argmin(np.where(good, distance - 0.025 * (b - a), np.inf))
    return int(b[i] - a[i])


def arcs(f0, left, right, median):
    """Voiced tail in semitones, 10 ms F0 grid, windows end at the last vowel."""
    tick = 20 + np.arange(len(f0)) * 10
    use = (tick >= left) & (tick < right) & (f0 > 110) & (f0 < 440)
    idx = np.flatnonzero(use)
    if len(idx) < 5:
        return None
    end = tick[idx[-1]] + 5
    st = 12 * np.log2(f0[idx] / median)
    bins = np.arange(-320, 1, 40)
    out = []
    for a, b in itertools.pairwise(bins):
        take = st[(tick[idx] >= end + a) & (tick[idx] < end + b)]
        out.append(np.median(take) if len(take) >= 2 else np.nan)
    return np.array(out)


def observations(plain, d, x):
    e, threshold = levels(x)
    f0 = pitch_track(x, threshold)
    voiced = f0[(f0 > 110) & (f0 < 440)]
    if len(voiced) < 5:
        return
    baseline = np.median(voiced)
    yield "pitch_hz", baseline
    yield (
        "pitch_range_st",
        12 * np.log2(np.percentile(voiced, 90) / np.percentile(voiced, 10)),
    )
    yield "p90_dbfs", np.percentile(e, 90)
    clock = np.r_[0, np.cumsum(d)] * HOP
    for match in EDGE.finditer(plain):
        i = match.start()
        start = max(plain.rfind(p, 0, i) for p in ".!?") + 1
        prev = plain[start:i].strip()
        if not prev:
            continue
        marker = match[0]
        x0, x1 = clock[i], clock[i + 2]
        gap = near_silence(e, threshold, (x0 + x1) * 0.5, x0 - 200, x1 + 200)
        kind = "comma" if marker == "," else "sentence"
        yield kind + "_ms", gap
        yield kind + "_clock_ms", x1 - x0
        if marker != ",":
            yield {"?": "query", "!": "exclaim", ".": "full"}[marker] + "_ms", gap
            yield ("short" if len(prev.split()) <= 2 else "long") + "_ms", gap
        if len(prev.split()) == 1:
            yield "single_word_" + kind + "_ms", gap
    start = 0
    for match in MARKS.finditer(plain):
        i = match.start()
        prev = plain[start:i].strip()
        marker = match[0]
        kind = (
            "question"
            if marker == "?"
            else "exclamation"
            if marker == "!"
            else "statement"
        )
        right = clock[-1] if i + 1 == len(plain) else (clock[i] + clock[i + 2]) * 0.5
        left = clock[start]
        start = i + 2
        if not prev:
            continue
        if kind == "question" and QUERY.search(prev):
            kind = "interrogative"
        arc = arcs(f0, left, right, baseline)
        if arc is not None:
            for j, v in enumerate(arc):
                yield f"{kind}_st_{j}", v
            if np.isfinite(arc[:4]).any() and np.isfinite(arc[4:]).any():
                yield kind + "_accent_st", np.nanmax(arc[4:]) - np.nanmedian(arc[:4])
            if np.isfinite(arc[5:]).any() and np.isfinite(arc[:4]).any():
                yield kind + "_rise_st", np.nanmedian(arc[5:]) - np.nanmedian(arc[:4])


def fit(root, folder):
    values = defaultdict(list)
    by_style = defaultdict(lambda: defaultdict(list))
    sources = Counter()
    for name, _, style, plain, d, _, x in original_records(root, folder):
        sources[name] += 1
        for key, value in observations(plain, d, x):
            values[key].append(value)
            if key in {"p90_dbfs", "pitch_hz", "pitch_range_st", "sentence_ms"}:
                by_style[style][key].append(value)
    return {
        "direct": digest(root / DIRECT),
        "scope": "Original 48 kHz Sound recordings from direct training, without pick04 or any validation rows. Pitch range between voiced p10 and p90. Pitch relative to each utterance in 40 ms windows for the final 320 ms of voicing. Internal gaps relative to the local 90th percentile level minus 30 dB. Zero for unmatched joins.",
        "rows": sum(sources.values()),
        "takes": len(sources),
        "all": {k: distribution(v) for k, v in sorted(values.items())},
        "styles": {
            s: {k: distribution(v) for k, v in sorted(d.items())}
            for s, d in sorted(by_style.items())
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--origin", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_turn_fit.json"))
    a = p.parse_args()
    report = fit(a.root, a.origin)
    save(a.out, report)
    print(report["rows"], report["takes"], flush=True)


if __name__ == "__main__":
    main()
