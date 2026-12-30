"""Post-flow carrier tracking and timbre tests with a known relative target.

Use the validation subset from fitting to debug the correction. Identical input
mel, output length and vocoder across conditions; no diffusion rerun per arm.
Do not publish the private waveform or the text of the direct reference.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from bench.voice_actor_fit import direct_pairs
from bench.voice_carrier import VERSION, Carrier, warp
from bench.voice_clock import ROOT, digest
from bench.voice_continuity import Timbre, fbank, mono, reference_data, unit
from bench.voice_flow_probe import voice
from bench.voice_links import save
from bench.voice_phrase_metrics import pitch
from bench.voice_quality import measure
from shira.mel_cadence import confidence
from shira.mel_emphasis import SOURCE

MODES = ("A", "B", "C")
FIELDS = (
    "error_st",
    "response",
    "coverage_percent",
    "hnr_db",
    "weak_core_pct",
    "interharmonic_db",
    "timbre",
    "self",
    "wobble_p90_cents",
)


def target(q, n):
    """A short falling attack plus two independent clocks, in semitones."""
    if not n or q.shape != ((n + 1) // 2, 4):
        raise ValueError("mismatched clock")
    grid = np.arange(n, dtype="f")
    movement = (
        -1.50 * np.exp(-grid / 55.0)
        - 0.44
        + 0.88 * np.sin(grid * 0.095)
        + 0.23 * np.sin(grid * 0.209)
    )
    voiced = np.repeat(np.clip((confidence(q) - 0.12) * 1.59, 0.0, 1.0), 2)
    return (movement * voiced[:n]).clip(-2.55, 2.55).astype("f")


def track(mono16, camp):
    _, _, f0, weight = pitch(mono16)
    return f0, weight, camp.embed(fbank(mono16))


def errors(initial, sung, delta):
    """10 ms F0 estimates from PCM, independent of the fitting comb filter."""
    f, w, _ = initial
    value, quality, _ = sung
    if len(f) != len(value):
        raise ValueError("alignment changed")
    grid = np.arange(len(delta)) * 256 / 24.0
    relative = np.interp(20.0 + 10.0 * np.arange(len(f)), grid, delta)
    mask = (w > 0.63) & (quality > 0.63)
    active = int((w > 0.63).sum())
    if mask.sum() < 8:
        raise ValueError("insufficient voiced comparison frames")
    change = (value - f)[mask]
    goal = relative[mask]
    return {
        "error_st": float(np.mean(abs(change - goal))),
        "response": float((change @ goal) / (goal @ goal + 0.001)),
        "coverage_percent": 100.0 * mask.sum() / active,
    }


def statistics(rows, count):
    """Paired resampling of whole validation utterances."""
    if (
        count < 2
        or len(rows) != len(MODES) * count
        or Counter(r["tag"] for r in rows) != Counter(dict.fromkeys(MODES, count))
    ):
        raise ValueError("missing carrier treatment")
    ids = [r["index"] for r in rows if r["tag"] == "A"]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate validation utterance")
    values = {}
    for tag in MODES:
        group = [r for r in rows if r["tag"] == tag]
        if [r["index"] for r in group] != ids:
            raise ValueError("unmatched utterances")
        features = np.asarray([[r[k] for k in FIELDS] for r in group], float)
        if not np.isfinite(features).all():
            raise ValueError("invalid speaker or pitch scores")
        values[tag] = features
    rng = np.random.default_rng(174803)
    index = rng.integers(0, count, size=(5000, count))
    paired = {}
    for start, end in (("A", "B"), ("A", "C"), ("B", "C")):
        diff = values[end] - values[start]
        means = diff[index].mean(1)
        ci = np.percentile(means, [2.5, 97.5], axis=0)
        paired[end + "-" + start] = {
            k: {
                "delta": round(float(np.mean(diff[:, j])), 6),
                "ci95": ci[:, j].round(6).tolist(),
            }
            for j, k in enumerate(FIELDS)
        }
    return {
        "cases": count,
        "means": {
            k: dict(zip(FIELDS, vals.mean(0).round(6).tolist(), strict=True))
            for k, vals in values.items()
        },
        "paired": paired,
    }


def evaluate(records, renderer, profile, camp, centroid):
    rows = []
    for index, item in enumerate(records):
        if item["g"] != "dev":
            continue
        mel = item["w"].astype("f")
        q = item["q"].astype("f")
        delta = target(q, len(mel))
        controls = np.repeat(q, 2, axis=0)[: len(mel)]
        for tag, changed in (
            ("A", mel),
            ("B", warp(mel, delta)),
            ("C", profile.restore(mel, controls, delta)),
        ):
            pcm = renderer(changed)
            meas = measure(pcm)
            sung = track(mono(pcm, 24000), camp)
            if tag == "A":
                anchor = sung
            row = errors(anchor, sung, delta)
            row.update(
                index=index,
                tag=tag,
                timbre=float(sung[2] @ centroid),
                self=float(sung[2] @ anchor[2]),
            )
            row.update({k: meas[k] for k in FIELDS if k not in row})
            rows.append(row)
        print("cases", len(rows) // 3, flush=True)
    return statistics(rows, 23)


def audit(records, base, model):
    v = voice(base)
    profile = Carrier.load(model, v.identity)
    if profile is None:
        raise ValueError("missing carrier profile")
    camp = Timbre(Path("data/raw/camp.onnx"))
    ref, _ = reference_data(Path("data/raw/voice2/voice.zip"), ())
    centroid = unit(np.stack([camp.embed(fbank(x)) for x in ref]).mean(0))
    return {
        "version": VERSION,
        "source": SOURCE,
        "weights": digest(model),
        "partition": "dev",
        **evaluate(records, v.synth.voc.render, profile, camp, centroid),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = direct_pairs(args.source, args.takes, args.base)
    result = audit(records, args.base, args.profile)
    save(args.out, result)


if __name__ == "__main__":
    main()
