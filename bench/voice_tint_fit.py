"""Estimate a cl15 spectral residual on disjoint original paired clocks."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from bench.voice_clock import ROOT, digest, direct_takes
from bench.voice_dialogue import args_for, render
from bench.voice_harmonics import MelBank
from bench.voice_links import save
from bench.voice_tint_profile import CLASSES, NODES, PAINT, VERSION, Tint, design
from shira import mel_stream as ms
from shira.mel import delivery_code
from shira.mel_emphasis import SOURCE
from shira.mel_sampler import DesktopVoice, interpretation

PENALTIES = (30, 120, 360, 1100)
SELECTED = 120
POOL = PAINT / np.maximum(PAINT.sum(0, keepdims=True), 0.1)
SEED = 870012


def frames(v, style, text, ids, hints, spans, seed):
    """No decoding of a held-out transcript. Use its known clock on both sides."""
    c = v.profile.controls(style, interpretation(style, 0, None)[1])
    c[1] *= 0.78
    blend = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)][None]
    enc = v.synth.enc
    x, y = enc.run(None, {"ids": ids[None], "hints": hints[None], "style": blend})
    x, y = v.dialogue.encode(text, blend, enc, x, y)
    x, y = ms.connect(text, blend, enc, x, y)
    x, y = ms.internal(text, blend, enc, x, y)
    x = v.diction.encode(text, blend, enc, x)
    x = v.word_release.encode(text, x)
    x = v.clusters.encode(text, x)
    align = args_for(x, spans)
    cond, p = v.synth.prior.run(None, align)
    cond, p = v.dialogue.adjust(text.replace("+", ""), spans, cond, p, connected=True)
    n = int(spans.sum())
    q = np.repeat(v.dialogue.estimate(cond), 2, axis=0)[:n]
    return q, render(v.synth, cond, p, seed, n), align["indices"][0, :n]


def collect(base, root):
    v = DesktopVoice(base, threads=1)
    if v.identity != SOURCE or not v.clusters:
        raise ValueError("calibrated cl15 required")
    chunks = []
    for j, (split, style, text, ids, h, d, mel) in enumerate(
        direct_takes(root, root / "cl15/report.json")
    ):
        q, w, i = frames(v, style, text, ids, h, d, j + SEED)
        if w.shape != mel.shape:
            raise ValueError("mismatched reference clock")
        label = 2 if split == "valid" else 1 if j % 8 == 3 else 0
        count = len(mel)
        chunks.append(
            {
                "real": mel.astype("f2"),
                "gen": w.astype("f2"),
                "q": q.astype("f2"),
                "class_id": np.asarray(list(text.replace("+", "")))[i],
                "meta": h[i, :4].astype("i1"),
                "item": np.full(count, j, "i2"),
                "part": np.full(count, label, "i1"),
            }
        )
    return {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}


def target(data):
    bank = MelBank()

    def spectrum(z):
        power = np.exp(np.clip(z * 2, -40, 24)) / bank.width
        return np.log(power @ POOL + 1e-13) * np.float32(10 / np.log(10))

    d = spectrum(data["real"]) - spectrum(data["gen"])
    # Keep slow differences in spectral balance. Do not equate the overall
    # loudness of a generated emotion with that of its paired reference.
    broadband = np.quantile(d[:, 1:13], 0.55, axis=1)
    return np.clip(d - 0.88 * broadband[:, None], -10.0, 10.0)


def train(features, residual, fit, weights, penalty):
    """Iteratively reweighted ridge regression with a bounded outlier cost."""
    x = features[fit].astype("d")
    y = residual[fit].astype("d")
    g = weights[fit]
    if not len(x) or penalty <= 0 or not np.any(g > 0):
        raise ValueError("empty condition or invalid penalty")
    a = g.copy()
    for _ in range(5):
        xt = x.T * a
        b = np.linalg.solve(xt @ x + penalty * np.eye(x.shape[1]), xt @ y)
        score = np.mean(abs(x @ b - y), axis=1)
        a = g / (1 + np.maximum(0.0, score - 4.5) * 0.30)
    return b.astype("f")


def metrics(data, features, residual, weights):
    """Mel-band errors, not end-to-end phonetic recognition or listener ratings."""
    metrics = {}
    for j, part in enumerate(("train", "dev", "valid")):
        active = (data["part"] == j) & (data["q"][:, 2] > -0.5)
        by_class = {}
        for family in CLASSES[:5]:
            ids = np.isin(data["class_id"], list(family)) & active
            if not ids.any():
                continue
            predicted = np.clip(features[ids] @ weights, -4.0, 4.0)
            mae = np.mean(abs(residual[ids] - predicted))
            base = np.mean(abs(residual[ids]))
            by_class[family] = {
                "n": int(ids.sum()),
                "before": round(float(base), 5),
                "after": round(float(mae), 5),
            }
        metrics[part] = by_class
    return metrics


def fit(data):
    z = {**data, **{k: data[k].astype("f") for k in ("real", "gen", "q", "meta")}}
    u = design(z["class_id"], z["meta"], z["q"])
    r = target(z)
    energy = z["q"][:, 2]
    confidence = np.clip((z["q"][:, 1] + 0.1) / 0.81, 0, 1)
    weights = np.clip((energy + 0.85) / 1.45, 0, 1) * (0.25 + 0.75 * confidence)
    selected = z["part"] == 0
    if not set(z["item"][selected]).isdisjoint(z["item"][~selected]):
        raise ValueError("cross-split utterances")
    scores = {}
    output = None
    for penalty in PENALTIES:
        co = train(u, r, selected, weights, penalty)
        scores[str(penalty)] = metrics(z, u, r, co)
        if penalty == SELECTED:
            output = Tint(SOURCE, co)
    if output is None:
        raise ValueError("penalty was not tested")
    return output, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=Path("reports/voice_tint_fit.json"))
    a = p.parse_args()
    data = collect(a.base, a.root)
    model, scores = fit(data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, source=SOURCE, version=VERSION, weights=model.weights)
    if Tint.load(a.out, SOURCE) is None:
        raise ValueError("invalid tint model")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    save(
        a.report,
        {
            "version": VERSION,
            "source": SOURCE,
            "profile": digest(a.out),
            "bytes": a.out.stat().st_size,
            "manifest": digest(a.root / "cl15/report.json"),
            "noise_seed": SEED,
            "bands_hz": NODES.tolist(),
            "parameters": model.weights.size,
            "method": "five rounds of iteratively reweighted ridge on 18 log-band residuals",
            "metric": "mean absolute error in dB before rendering, clipped diagnostic predictions",
            "penalty": SELECTED,
            "takes": {
                name: len(np.unique(data["item"][data["part"] == i]))
                for i, name in enumerate(("train", "dev", "valid"))
            },
            "frames": dict(sorted(Counter(int(p) for p in data["part"]).items())),
            "errors": scores,
        },
    )


if __name__ == "__main__":
    main()
