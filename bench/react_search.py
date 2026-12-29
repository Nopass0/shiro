"""Dev scorer plus exact reference replay for multi-action timing search."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bench.motion_early import events, stats
from bench.motion_eval import apply
from bench.react import DECISION, base, sha, summary
from bench.react_choose import choose, margins, realize
from bench.react_joint import classify, dataset, multi


def inputs(raw, old, y):
    key, aim = old
    alt = key.copy()
    alt[:, [0, 4]] = 0.0
    sprint = alt[:, 5] >= DECISION["keys"][5]
    pred = apply(alt, aim, DECISION)[0]
    pred[:, 5] = sprint
    t = events(y, y[:, 9:])
    powers = np.array([1, 2, 4, 8, 16, 32, 64], np.uint16)
    held = np.ascontiguousarray((pred[:, :7] > 0.5).astype(np.uint16) @ powers)
    held += (key[:, 1] > np.maximum(key[:, 0], 0.651)).astype(np.uint16) * 128
    labels = np.ascontiguousarray((y[:, :7] > 0.5).astype(np.uint16) @ powers)
    labels += t[:, 2].astype(np.uint16) * 256 + t[:, 3].astype(np.uint16) * 512
    v = np.concatenate(
        [
            raw[:, 12:24] @ multi(),
            raw[:, 24:36] @ multi(),
            raw[:, 36:40],
            raw[:, [12, 24]],
        ],
        axis=1,
    )
    return np.ascontiguousarray(v, np.float32), held, labels


def penalty(m):
    # Respect exact onset timing as well as the existing motion score.
    return (
        m["objective"]
        + 0.23 * (m["exact"] - 0.04)
        + 0.08 * (m["two"] - 0.55)
        - 0.45 * max(0, m["idle"] - 0.13)
        - 0.7 * max(0, 0.58 - m["score"])
        - 0.6 * max(0, 0.435 - m["triple"])
    )


def build(root):
    filename = Path(root) / "shiro_react_score.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-shared",
            "-std=c++17",
            "-fPIC",
            str(Path(__file__).with_name("react_score.cpp")),
            "-o",
            str(filename),
        ],
        check=True,
    )
    module = C.CDLL(str(filename.resolve()))
    code = module.run
    ptr = np.ctypeslib.ndpointer
    f = ptr(dtype=np.float32, flags="C_CONTIGUOUS")
    u = ptr(dtype=np.uint16, flags="C_CONTIGUOUS")
    code.argtypes = [
        C.c_int,
        f,
        u,
        u,
        ptr(dtype=np.int32, flags="C_CONTIGUOUS"),
        C.c_int,
        f,
        f,
        ptr(dtype=np.uint8, flags="C_CONTIGUOUS"),
    ]
    code.restype = None
    return code


def evaluate(fn, rows, starts, params):
    p = np.ascontiguousarray(params, np.float32)
    n = len(rows[0])
    offsets = np.ascontiguousarray(starts, np.int32)
    if (
        p.shape != (12,)
        or rows[0].shape != (n, 22)
        or any(v.shape != (n,) for v in rows[1:])
    ):
        raise ValueError("bad dimensions")
    if (
        offsets.ndim != 1
        or offsets[0] != 0
        or offsets[-1] >= n
        or not (np.diff(offsets) > 0).all()
    ):
        raise ValueError("bad offsets")
    out = np.empty(24, np.float32)
    actions = np.empty(n, np.uint8)
    fn(n, *rows, offsets, len(offsets), p, out, actions)
    a = out.astype(float)
    motion = a[:7].mean()
    score = 0.42 * motion + 0.22 * a[7] + 0.23 * a[8] + 0.13 * a[9]
    exact, near, two = a[12:].reshape(3, 4).mean(1)
    objective = score + 0.12 * a[11] + 0.18 * exact + 0.12 * near - 0.22 * a[10]
    info = {
        "movement": motion,
        "w": a[0],
        "jump": a[4],
        "yaw": a[7],
        "double": a[8],
        "triple": a[9],
        "idle": a[10],
        "macro": a[11],
        "score": score,
        "objective": objective,
        "exact": exact,
        "near": near,
        "two": two,
    }
    return {k: round(float(v), 6) for k, v in info.items()}, actions


def decode_params(params):
    w, j, t, pair, triple, quiet, future, pulse, scaling, dk, da, rest = params
    return (
        {
            "cut": [w, j, t],
            "pair": pair,
            "triple": triple,
            "quiet": quiet,
            "lead": future,
            "pulse": pulse,
            "scaling": scaling,
        },
        np.array([dk, dk, da, da], "f"),
        rest,
    )


def reference(raw, old, begins, params):
    spec, mag, rest = decode_params(params)
    m, idle = margins(raw, **spec)
    if not mag.any():
        actions = choose(m, idle)
    else:
        # A previous action is always the model's own. The first frame
        # initializes the encoder but is not sent to the game.
        from bench.react_choose import FEATURES, TABLE

        acts = np.arange(len(raw), dtype=np.int32)
        scale = np.array(
            [spec["scaling"], spec["scaling"] * 1.35, 1.0, 1.0], np.float32
        )
        impulse = (
            (raw[:, 36:40] - rest * np.array([0.022, 0.012, 0.075, 0.075], "f"))
            * scale
            * mag
        )
        common = m @ FEATURES.T
        common[:, 0] += idle
        valid = TABLE.copy()
        for start, end in zip(begins, [*begins[1:], len(raw)], strict=True):
            prev = np.zeros(4, np.float32)
            for i in range(start, end):
                acts[i] = np.argmax(common[i] + valid @ (impulse[i] * (1 - prev)))
                if i == start:
                    continue
                prev = TABLE[acts[i]].copy()
                if old[0][i, 1] >= DECISION["keys"][1] and old[0][i, 1] > max(
                    0.651, old[0][i, 0]
                ):
                    prev[0] = 0.0
        actions = acts
    return actions


def reset(v, begins):
    k, a = v
    k[begins, :7] = 0.0
    a[begins] = 0.0
    return k, a


def dev(args, fn):
    torch.set_num_threads(1)
    data, y, begins = dataset(args.cache, "dev")
    old = base(data[1])
    before = stats(y, *reset(apply(*old, DECISION), begins), begins)
    print("frozen", summary(before), flush=True)
    for path in args.weights:
        rng = np.random.default_rng(args.seed)
        raw, cfg = classify(path, data)
        rows = inputs(raw, old, y)
        seed = [0.415, 0.34, 0.345, 0.4, 0.7, 0.32, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        m, act = evaluate(fn, rows, begins, seed)
        ref = reference(raw, old, begins, seed)
        if not np.array_equal(act, ref):
            raise ValueError("mismatch " + str(np.count_nonzero(act != ref)))
        truth = summary(stats(y, *reset(realize(old, ref), begins), begins))
        assert max(abs(m[k] - v) for k, v in truth.items()) < 2e-5, (m, truth)
        trials = []
        lo = np.array([0.325, 0.25, 0.27, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0])
        hi = np.array([0.54, 0.50, 0.5, 1.0, 1.3, 0.55, 0.80, 0.65, 1.6, 2.4, 2.5, 2.5])
        if args.fixed:
            hi[9:] = [0.0, 0.0, 1.0]
            lo[11] = 1.0
        best = 0.0
        for i in range(args.iterations):
            if i == 0:
                p = seed
            else:
                if i < 40 or rng.random() < 0.08:
                    center = seed
                    std = 0.23
                else:
                    idx = int(rng.integers(0, min(12, len(trials))))
                    center = trials[idx]["params"]
                    std = rng.uniform(0.02, 0.15)
                prop = np.array(center) + rng.normal(0.0, std, len(seed)) * (hi - lo)
                p = np.clip(prop, lo, hi).round(4).tolist()
            measure, _ = evaluate(fn, rows, begins, p)
            s = round(penalty(measure), 7)
            trials.append({"params": p, "measure": measure, "value": s})
            trials.sort(key=lambda v: v["value"], reverse=True)
            del trials[50:]
            if s > best:
                best = s
                if i == 0 or i > 80:
                    print(
                        path.stem,
                        i,
                        s,
                        measure["exact"],
                        measure["triple"],
                        measure["idle"],
                        flush=True,
                    )
        best = trials[0]["params"]
        _, got = evaluate(fn, rows, begins, best)
        verify = reference(raw, old, begins, best)
        mismatches = np.nonzero(got != verify)[0]
        if len(mismatches) > 5:
            raise ValueError("mismatch at " + str(mismatches[:8]))
        measures = stats(y, *reset(realize(old, verify), begins), begins)
        output = {
            "model": path.stem,
            "training": cfg,
            "sha256": sha(path),
            "iterations": args.iterations,
            "seed": args.seed,
            "fixed": args.fixed,
            "baseline": before,
            "finalists": trials[:10],
            "checked": measures,
            "rounding": len(mismatches),
        }
        out = args.cache / (
            path.stem + ("-fixed.json" if args.fixed else "-pulse.json")
        )
        out.write_text(json.dumps(output, indent=1) + "\n")
        print(path.stem, "verified", summary(measures), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--iterations", type=int, default=420)
    p.add_argument("--seed", type=int, default=937)
    p.add_argument("--fixed", action="store_true")
    with TemporaryDirectory() as d:
        dev(p.parse_args(), build(d))
