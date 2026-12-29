"""Distil the cl15 melody head and learn a small optional dialogue adapter.

Requires local cl15 graphs, the matching v2 voice profile and the approved
private direct speech partition. Does not download, alter or export any speech
or original graph. Training taps a hidden value in a private in-memory copy.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from bench.voice_clock import BASE, ROOT, digest, direct_takes
from bench.voice_harmonics import MelBank
from shira.mel import durations, stretch
from shira.mel_dialogue import VERSION, Dialogue, envelope, harmonics
from shira.mel_profile import VoiceProfile
from shira.mel_sampler import DesktopVoice, interpretation
from shira.mel_stream import _Prefix

BANK = MelBank()
CENTRES = np.array(
    [120, 238, 360, 500, 700, 980, 1450, 2100, 2650, 3400, 4600, 6000, 7700, 9900]
)
# The first is a spoken count, the second a voiced re-entry.
NOT_AIR = {(122, 28), (152, 62)}


def tapped_graph(path):
    graph = onnx.load(path)
    tensors = {
        v.name: onnx.numpy_helper.to_array(v).astype("f")
        for v in graph.graph.initializer
        if v.name.startswith(("tune.", "guess."))
    }
    # The 4-D contour is gathered for harmonic expansion. Resolve the output
    # by producer and use, without relying on transient ONNX node numbers.
    gather = [v for v in graph.graph.node if v.op_type == "Gather"]
    names = {v.input[0] for v in gather}
    taps = [
        v.output[0]
        for v in graph.graph.node
        if v.op_type == "Gemm" and v.output[0] in names
    ]
    if len(taps) != 1:
        raise ValueError("expected one melody projection")
    graph.graph.output.append(
        onnx.helper.make_tensor_value_info(
            taps[0], onnx.TensorProto.FLOAT, ["pairs", 4]
        )
    )
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    return ort.InferenceSession(
        graph.SerializeToString(), cfg, providers=["CPUExecutionProvider"]
    ), tensors


def detail(q, tensors):
    """Original nonlinear contour substitution before flow and prior."""

    def linear(x, key):
        return x @ tensors[key + ".weight"].T + tensors[key + ".bias"]

    u = q[:, :1] * np.asarray([1, 2, 4, 8], "f")
    x = linear(np.concatenate([q, np.sin(u), np.cos(u)], axis=1), "tune.0")
    return linear(x / (1 + np.exp(np.clip(-x, -60, 60))), "tune.2")


def ridge(x, y, regularizer):
    lhs = x.T @ x
    lhs.flat[:: len(lhs) + 1] += regularizer
    return np.linalg.solve(lhs, x.T @ y).astype("f")


def readout_features(c):
    return np.column_stack((c, np.ones(len(c), "f")))


def fit(conditions, targets, train, tensors):
    """Pin the local pitch response of the frozen model in 36 dimensions."""
    w = ridge(readout_features(conditions[train]), targets[train], 8.0)
    residual = readout_features(conditions[~train]) @ w - targets[~train]
    scores = {"readout_mae": np.mean(np.abs(residual), axis=0).tolist()}
    terms = []
    shifts = []
    for gain in (0.20, 0.45, 0.70):
        q = targets[train]
        u = q.copy()
        u[:, 0] *= 1.0 - gain
        terms.append(harmonics(u) - harmonics(q))
        diff = detail(u, tensors) - detail(q, tensors)
        shifts.append(np.column_stack((diff, diff @ tensors["guess.weight"].T)))
    response = ridge(np.vstack(terms), np.vstack(shifts), 0.1)
    q = targets[~train]
    u = q.copy()
    u[:, 0] *= 0.54
    shift = detail(u, tensors) - detail(q, tensors)
    oracle = np.column_stack((shift, shift @ tensors["guess.weight"].T))
    fitted = readout_features(conditions[~train]) @ w
    trial = fitted.copy()
    trial[:, 0] *= 0.54
    estimated = (harmonics(trial) - harmonics(fitted)) @ response
    scores["no_adapter_mae"] = float(np.mean(np.abs(oracle)))
    scores["linked_context_mae"] = float(np.mean(np.abs(estimated - oracle)))
    return w, response, scores


def log_power(x):
    return 10 * np.log10(np.maximum(1e-10, x))


def bands(m):
    p = BANK.power(m)
    edges = np.r_[80, np.sqrt(CENTRES[1:] * CENTRES[:-1]), 11900]
    return log_power(
        np.stack(
            [p[:, BANK.band(a, b)].sum(1) for a, b in itertools.pairwise(edges)], axis=1
        )
    )


def fit_colour(q, ds):
    """Train bounded spectral compensation on aligned, clearly voiced vowels."""
    a = envelope(q)
    raw = bands(ds["audio"]) - bands(ds["synth"])
    raw -= 0.45 * np.clip(np.mean(raw[:, 1:8], axis=1, keepdims=True), -3, 3)
    target = np.clip(raw, -7, 7)
    valid = ds["vowel"] & (q[:, 1] > 0.25)
    selected = valid & ds["train"]
    dev = valid & ~ds["train"]
    if not selected.any() or not dev.any():
        raise ValueError("empty spectral partition")
    weights = selected.astype("f")
    for _ in range(4):
        wa = a.T * weights
        z = np.linalg.solve(wa @ a + np.eye(a.shape[1]) * 360, wa @ target)
        delta = np.abs(a @ z - target)
        weights = selected.astype("f") / np.maximum(1.0, np.median(delta, axis=1) / 3.5)
    score = {
        "vowel_frames": int(selected.sum()),
        "dev_vowel_frames": int(dev.sum()),
        "bands_unadapted_mae": float(np.abs(target[dev]).mean()),
        "bands_full_estimate_mae": float(np.abs(target[dev] - a[dev] @ z).mean()),
    }
    z = np.stack([np.interp(BANK.center, CENTRES, w) for w in z]).astype("f")
    return z, score


def breath_candidates(j, text, spans, mel):
    """Take low-energy unvoiced, upper-mid-dominant speech pauses only."""
    e = log_power(BANK.power(mel).sum(1))
    level = np.percentile(e, 90)
    for i, c in enumerate(text.replace("+", "")[:-1]):
        if c not in ".!?,:" or (j, i) in NOT_AIR:
            continue
        start = int(spans[:i].sum())
        end = start + int(spans[i : i + 2].sum())
        if end - start < 21:
            continue
        sample = mel[start + 2 : end - 3]
        power = BANK.power(sample)
        delta = e[start + 2 : end - 3] - level
        high = log_power(
            power[:, BANK.band(1600, 5600)].sum(1)
            / power[:, BANK.band(150, 900)].sum(1)
        )
        keep = (delta < -25) & (delta > -48)
        if np.median(delta) < -46 or np.median(high) < 3 or keep.sum() < 10:
            continue
        grid = np.linspace(0, 1, 24)
        x = np.linspace(0, 1, len(sample))[keep]
        value = np.stack([np.interp(grid, x, v[keep]) for v in sample.T], axis=1)
        value -= np.median(e[start + 2 : end - 3][keep]) * np.float32(
            np.log(10.0) / 20.0
        )
        yield value


def fit_air(takes):
    samples = np.array(takes, "f")
    if len(samples) < 8:
        raise ValueError("too few breath-like gaps")
    target = np.median(samples, axis=0)
    target -= np.median(log_power(BANK.power(target).sum(1))) * np.float32(
        np.log(10.0) / 20.0
    )
    err = samples - target[None]
    u, s, v = np.linalg.svd(err.reshape(-1, 100), full_matrices=False)
    basis = (v[:8].T * s[:8] / np.sqrt(len(u))).T.astype("f")
    coefs = (u[:, :8] * np.sqrt(len(u))).reshape(len(takes), -1, 8)
    rho = (coefs[:, 1:, :] * coefs[:, :-1, :]).mean((0, 1)).clip(0, 0.97)
    noise = (err - coefs @ basis).std(axis=(0, 1)).astype("f")
    return {"breath": target, "basis": basis, "rho": rho.astype("f"), "noise": noise}


def args_for(x, spans):
    indices, phase = stretch(spans)
    if len(indices) % 2:
        indices = np.append(indices, indices[-1])
        phase = np.vstack([phase, phase[-1]])
    return {"features": x, "indices": indices[None], "phase": phase[None]}


def render(net, cond, prior, seed, n):
    """Four steps with v2 constants, on the same clock as the direct sample."""
    spec = np.random.default_rng(seed).standard_normal(
        prior.shape, dtype="f"
    ) * np.float32(0.58)
    ts = np.linspace(0, 1, 5, dtype="f") ** np.float32(0.82)
    solver = _Prefix(net.flow, cond, spec, ts, net.radius, net.lookahead)
    if not solver.advance(len(cond[0]), lambda: False):
        raise RuntimeError("incomplete speech rendering")
    return np.clip((prior + 0.5 * spec).reshape(-1, 100)[:n] * 2 - 2, -11.625, 5.375)


def collect(args, net, profile):
    oracle, tensors = tapped_graph(args.base / "mel/prior.onnx")
    conditions = []
    aligned = []
    pauses = []
    counts = {"train": 0, "dev": 0, "excluded": 0}
    for j, (split, style, text, ids, h, v, m) in enumerate(
        direct_takes(args.source, args.reference)
    ):
        if split == "valid":
            counts["excluded"] += 1
            continue
        train = j % 8 != 3
        counts["train" if train else "dev"] += 1
        if train:
            pauses.extend(breath_candidates(j, text, v, m))
        ctrl = profile.controls(style, interpretation("neutral", 0, None, style)[1])
        net.settings.update(
            controls=ctrl, acting_gain=0.6 if style == "playful" else 1.0
        )
        x, d = net.enc.run(
            None, {"ids": ids[None], "hints": h[None], "style": net.controls(style)}
        )
        pred = profile.timing(h, x, d)
        spans = durations(pred, h, 1.09, text=text, phrasing=0.65)
        cond, _, q = oracle.run(None, args_for(x, spans))
        conditions.append({"c": cond[0], "q": q, "train": np.full(len(q), train)})
        align = args_for(x, v)
        cond, prior = net.prior.run(None, align)
        y = render(net, cond, prior, j + 731, len(m))
        voice = h[align["indices"][0, : len(m)], 1] > 0
        aligned.append(
            {
                "c": cond[0],
                "audio": m,
                "synth": y,
                "vowel": voice,
                "train": np.full(len(m), train),
            }
        )
        if j % 24 == 0:
            print(f"Scored direct row {j}", flush=True)
    a = {k: np.concatenate([r[k] for r in conditions]) for k in conditions[0]}
    w, response, scores = fit(a["c"], a["q"], a["train"], tensors)
    del a, conditions
    qs = np.concatenate(
        [
            np.repeat(readout_features(r["c"]) @ w, 2, axis=0)[: len(r["audio"])]
            for r in aligned
        ]
    )
    data = {
        k: np.concatenate([r[k] for r in aligned])
        for k in ("audio", "synth", "vowel", "train")
    }
    colour, cs = fit_colour(qs, data)
    return dict(readout=w, response=response, colour=colour, **fit_air(pauses)), {
        "direct_rows": counts,
        "breath_candidates": len(pauses),
        **scores,
        **cs,
    }


def run(args):
    voice = DesktopVoice(args.base, threads=1, calibrated=False)
    profile = VoiceProfile.load(args.profile, voice.identity)
    if profile is None:
        raise ValueError("matching v2 profile required")
    weights, scores = collect(args, voice.synth, profile)
    Dialogue(voice.identity, **weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, source=voice.identity, version=VERSION, **weights)
    report = {
        "source": voice.identity,
        "profile": digest(args.profile),
        "version": VERSION,
        "reference": digest(args.reference),
        "digest": digest(args.out),
        "size": args.out.stat().st_size,
        "parameters": sum(a.size for a in weights.values()),
        **scores,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--reference", type=Path, default=ROOT / "cl15/report.json")
    p.add_argument("--profile", type=Path, default=Path("models/voice_profile.npz"))
    p.add_argument("--out", type=Path, default=Path("models/voice_dialogue.npz"))
    p.add_argument(
        "--report", type=Path, default=Path("reports/voice_dialogue_fit.json")
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
