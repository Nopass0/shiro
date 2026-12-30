"""Estimate a phase-dependent normalized spectral target for initial Russian И.

Only uses the training split of the checked cl15 shards. Quantize the fitted
profile to 0.001 natural log magnitude before embedding it in mel_entry.py.
The held-out set here is very small. Run bench.voice_entry separately to
measure whether the control transfers to synthesized, unseen utterances.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from bench.voice_cadence_fit import sources
from bench.voice_clock import ROOT, digest, entries
from bench.voice_links import save
from scripts.speech_shards import restore
from shira.mel_dialogue import CENTRES
from shira.mel_entry import TEMPLATE, normalized

_FOLLOW = set("цсшзкхтпфбдглмнрчж")


def collect(root):
    for group, part, _, row in entries(root, sources(root)):
        if row["cer"] > 0.04 or (group != "direct" and row["alignment"] < 0.72):
            continue
        text = row["stress"]
        plain = text.replace("+", "")
        if len(plain) < 2 or plain[0] != "и" or plain[1] not in _FOLLOW:
            continue
        spans = [int(v) for c, v in zip(text, row["dur"], strict=True) if c != "+"]
        end = spans[0] + spans[1]
        if not 5 <= end <= 57:
            continue
        # Store the same half-precision clipped training frames as used
        # when fitting without the speech graphs or the vocoder resident.
        x = restore(row["mel"][:39]).astype("f2").astype("f")
        if len(x) != 39:
            raise ValueError("short training utterance")
        yield part, end, x


def trajectory(x, end):
    p = np.log(np.exp(np.clip(2 * x, -30, 25)).sum(-1))
    low = x[:, :, (CENTRES < 720) & (CENTRES > 150)].max(-1)
    high = x[:, :, CENTRES >= 4100].max(-1)
    mid = x[:, :, (CENTRES >= 2100) & (CENTRES < 3200)].max(-1)
    voiced = (p >= p.max(1, keepdims=True) - 3.6) & (high - low < -0.3) & (mid > -2.0)
    a = voiced.argmax(1)
    b = np.argmax(~voiced & (np.arange(x.shape[1])[None, :] >= a[:, None] + 2), 1)
    b[b == 0] = x.shape[1]
    valid = (b - a >= 5) & (b - a <= 22) & (a <= 23) & (b <= end + 6)
    phases = (np.arange(5) + 0.5) / 5
    position = a[:, None] * (1 - phases) + b[:, None] * phases - 0.5
    lo = position.astype("i4").clip(0, x.shape[1] - 2)
    i = np.arange(len(x))[:, None]
    sample = x[i, lo] + (position - lo).astype("f")[:, :, None] * (
        x[i, lo + 1] - x[i, lo]
    )
    return normalized(sample), valid


def fit(root):
    splits, end, mel = zip(*collect(root), strict=True)
    parts = np.asarray(splits)
    z, valid = trajectory(np.stack(mel), np.asarray(end))
    train = z[valid & (parts == "train")]
    hold = z[valid & (parts == "valid")]
    weights = np.round(1000 * np.median(train, axis=0)).astype("<i2")
    if not np.array_equal(weights, np.round(1000 * TEMPLATE).astype("<i2")):
        raise ValueError("fitted profile differs from embedded coefficients")

    def score(data):
        return round(float(np.mean(np.abs(data - TEMPLATE))), 5)

    return {
        "cl15_report": digest(root / "cl15/report.json"),
        "parameters": int(weights.size),
        "profile_i16_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
        "unit": "0.001 natural log magnitude",
        "candidates": len(z),
        "included_train": len(train),
        "included_valid": len(hold),
        "train_mae_ln": score(train),
        "valid_mae_ln": score(hold),
        "max_i16_difference_installed": 0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/voice_entry_fit.json"))
    a = p.parse_args()
    save(a.out, fit(a.root))


if __name__ == "__main__":
    main()
