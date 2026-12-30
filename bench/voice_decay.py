"""Audit timing labels against actual power crossings of aligned source mels.

The markers are acoustic thresholds. Neither denotes the true phoneme boundary.
Use this to detect supervision conventions before learning any duration targets.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest, entries
from scripts.speech_shards import restore
from shira.mel import letters
from shira.mel_final import VOWELS

ENDING = re.compile(r"(?<= )([+а-яё]{3,17})[.!?]$")


def category(text, durations):
    term = ENDING.search(text)
    if term is None or term.start() <= 4:
        return
    word = term[1].replace("+", "")
    if term[1].count("+") + word.count("ё") != 1 or sum(c in VOWELS for c in word) < 2:
        return
    _, flags, d = letters(text, durations)
    if d[-2] <= 0:
        return
    if flags[-2, 1] and not flags[-2, 2]:
        label = "pair" if word[-2] in VOWELS else "vowel"
    elif flags[-2, 2] or flags[-3, 2]:
        label = "accent_near_end"
    else:
        label = "other"
    return label, d


def crossings(mel, d):
    """Return signed offsets from the nominal last letter end. Negative is earlier."""
    if mel.ndim != 2 or mel.shape != (sum(d), 100) or not len(mel):
        raise ValueError("inconsistent source timing")
    power = np.exp(2 * mel)
    full = 10 * np.log10(power.sum(1))
    reference = np.percentile(full, 90)
    low = 10 * np.log10(power[:, :23].sum(1)) - reference
    full -= reference
    end = len(mel) - int(d[-1])

    def last(active):
        offsets = np.flatnonzero(active)
        return (int(offsets[-1]) + 1 if offsets.size else 0) - end

    return [
        int(d[-2]),
        int(d[-1]),
        last(low >= -22),
        last(full >= -28),
        float(np.mean(full[-3:])),
    ]


def stats(rows):
    x = np.asarray(rows)
    return {
        "count": len(x),
        "percentiles": np.percentile(x, [10, 50, 90], axis=0).round(3).tolist(),
        "earlier_low_crossing": int(np.sum(x[:, 2] < 0)),
        "earlier_full_crossing": int(np.sum(x[:, 3] < 0)),
    }


def aggregate(rows):
    counts = Counter((r[0], r[1]) for r in rows)
    common = []
    for (letter, gap), _ in counts.most_common(3):
        subset = [r for r in rows if (r[0], r[1]) == (letter, gap)]
        common.append({"frames": [letter, gap], **stats(subset)})
    return {**stats(rows), "most_common": common}


def collect(root):
    ref = root / "cl15/report.json"
    buckets = defaultdict(list)
    for group, part, _, row in entries(root, json.loads(ref.read_text())["shards"]):
        if group == "direct" or row["alignment"] < 0.66 or row["cer"] > 0.06:
            continue
        ending = category(row["stress"], row["dur"])
        if ending:
            label, d = ending
            buckets[part, label].append(crossings(restore(row["mel"]), d))
    report = {
        "source_sha256": digest(ref),
        "scope": "cl15 synthetic training sources and validation, no direct voice bank. Acoustic proxies, not phone times.",
        "columns": [
            "letter_frames",
            "punctuation_frames",
            "low_22dB_offset",
            "broad_28dB_offset",
            "last_3_mean_dB",
        ],
        "percentiles": [10, 50, 90],
        "reference": "dB relative to p90 full-band power in utterance. Low is first 23 of 100 cl15 mel bands.",
        "frames_ms": 256 / 24,
        "partitions": {},
    }
    for (part, label), values in sorted(buckets.items()):
        report["partitions"].setdefault(part, {})[label] = aggregate(values)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/voice_decay.json"))
    a = p.parse_args()
    report = collect(a.root)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for part, values in report["partitions"].items():
        print(part, {k: v["count"] for k, v in values.items()})


if __name__ == "__main__":
    main()
