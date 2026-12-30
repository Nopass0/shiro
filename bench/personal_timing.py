"""One demonstration for the frozen joint motor policy. No learner uses a query label."""

from __future__ import annotations

import json

import numpy as np

from bench.motion_coach import BREAK, SCORE, SHOW, UNIT
from bench.motion_study import index, locked, sha
from bench.react import DECISION, base, history
from bench.react_cache import BASE, CONFIG, FAMILIES, files
from bench.react_joint import classify, table
from bench.react_release import LOCK, MODELS
from scripts.vpt_stream import cache_path

ROLES = {"timing": "primary", "timing_alternate": "other_optimizer"}
COHORTS = {"dev": ("manifest", "expanded"), "held": ("followup", "reaction")}
SOURCES = files(FAMILIES)
DESIGN = table()[:, :2].copy()
OFF = {"gain": 0.0, "ridge": 1.0, "cap": 0.0, "pair": False, "side": 0.0}
QUIET = {"gain": 0.65, "ridge": 8.0, "cap": 1.25}


def select(which):
    all_rows = index(SOURCES)
    return {
        ep: m
        for ep, (name, m) in sorted(all_rows.items())
        if name in COHORTS[which] and m["part"] == ("dev" if which == "dev" else "test")
    }


def parameters(policy):
    spec = json.loads(LOCK.read_bytes())
    if locked(CONFIG, BASE) != DECISION or sha(BASE) != spec["base"]:
        raise ValueError("Unrecognized base policy")
    row = spec["candidates"][spec["selected"][ROLES[policy]]]
    if (
        sha(MODELS / f"{policy}.npz") != row["sha256"]
        or sha(MODELS / f"{policy}.bin") != row["binary"]
    ):
        raise ValueError("Wrong timing adapter")
    return row["params"]


def windows(n):
    for begin in range(0, n - UNIT + 1, UNIT):
        yield begin, begin + SHOW + BREAK


def infer(encoder, x, policy):
    """Cold starts for both support and query video segments."""
    import torch

    params = parameters(policy)
    x = np.ascontiguousarray(x, dtype=np.float32).copy()
    if x.shape != (len(x), SHOW, 244) or not np.all(np.isfinite(x)):
        raise ValueError("Bad vision feature block")
    # Suppress all temporal features on a cold frame. Spatial features
    # depend on the current frame alone, as in Controller.motion.
    x[:, 0, :240].reshape(len(x), 24, 10)[:, :, 5:] = 0.0
    x[:, 0, 240:] = 0.0
    with torch.inference_mode():
        encoded = torch.relu(encoder.encoder(torch.from_numpy(x)))
        state, _ = encoder.memory(encoded)
        plan = encoder.plan(state)
        z = encoder.motor(torch.cat([encoded, state, torch.tanh(plan)], -1))
        vis = torch.cat([encoded, state], -1).flatten(end_dim=1).numpy()
        all_scores = np.concatenate(
            [z.numpy(), plan.numpy(), x[:, :, -4:]], axis=-1
        ).reshape(-1, 54)
        starts = list(range(0, len(all_scores), SHOW))
        out, _ = classify(
            MODELS / f"{policy}.npz",
            (vis, all_scores, history(len(all_scores), starts)),
        )
        joint = out[:, 12:24] + params[6] * (out[:, 24:36] - out[:, 12:24])
        key, angle = base(all_scores)
        return np.concatenate([joint, out[:, 36:40], key, angle], axis=1).reshape(
            len(x), SHOW, 27
        )


def prepare(roots, split, policy):
    import torch

    from bench.motion_eval import load

    if len(roots) != len(set(roots)) or SHOW != SCORE:
        raise ValueError("Wrong roots or incompatible windows")
    torch.set_num_threads(1)
    net = load(BASE)
    result = []
    truth = []
    names = []
    at = []
    for episode, meta in select(split).items():
        existing = [
            cache_path(root, episode)
            for root in roots
            if cache_path(root, episode).is_file()
        ]
        if len(existing) != 1:
            raise ValueError(f"Expected one local episode per ID ({episode})")
        with np.load(existing[0], allow_pickle=False) as f:
            if json.loads(f["meta"].tobytes()) != meta:
                raise ValueError("Episode identity")
            x = f["x"]
            y = f["y"]
        if x.shape != (meta["count"], 244) or y.shape != (len(x), 11):
            raise ValueError("Episode shape")
        spans = list(windows(len(x)))
        if not spans:
            continue
        selected = np.array(spans)[:, :, None] + np.arange(SHOW)
        result.append(
            infer(net, x[selected].reshape(-1, SHOW, 244), policy).reshape(
                -1, 2, SHOW, 27
            )
        )
        truth.append(y[selected].astype("f"))
        names.extend([episode] * len(spans))
        at.extend(i for i, _ in spans)
    data = (
        np.concatenate(result),
        np.concatenate(truth),
        np.array(names),
        np.array(at),
    )
    validate(*data, split)
    return data


def validate(x, truth, names, at, split):
    expected = [
        (k, i) for k, row in select(split).items() for i, _ in windows(row["count"])
    ]
    n = len(expected)
    if (
        list(zip(names, at, strict=True)) != expected
        or x.shape != (n, 2, SHOW, 27)
        or truth.shape != (n, 2, SHOW, 11)
    ):
        raise ValueError("Missing or overlapping windows")
    if not (
        np.isfinite(x).all()
        and np.isfinite(truth).all()
        and (np.abs(x[:, :, :, :12].sum(-1) - 1) < 1e-5).all()
        and (x[:, :, :, :25] >= 0).all()
        and (x[:, :, :, :25] <= 1).all()
    ):
        raise ValueError("Nonfinite or invalid model probabilities")


def support_stats(pred, labels):
    """Sufficient statistics for the 159 warm demonstration ticks."""
    if pred.shape != (len(pred), SHOW, 27) or labels.shape != (len(pred), SHOW, 7):
        raise ValueError("One keyboard-only demonstration per subject")
    if not (
        np.isfinite(pred).all()
        and np.isfinite(labels).all()
        and np.isin(labels, [0.0, 1.0]).all()
        and np.all(pred[:, :, :12] >= 0)
        and np.allclose(pred[:, :, :12].sum(-1), 1.0, atol=1e-5)
    ):
        raise ValueError("Invalid demonstration")
    joint = pred[:, 1:, :12]
    pj = joint @ DESIGN
    p = pred[:, 1:, 16:23]
    y = labels[:, 1:]
    delta = y[:, :, [0, 4]] - pj
    r = delta.sum(1)
    diag = (pj * (1.0 - pj)).sum(1)
    cov = (joint[:, :, 9:].sum(2) - pj[:, :, 0] * pj[:, :, 1]).sum(1)
    r7 = (y - p).sum(1)
    d7 = (p * (1.0 - p)).sum(1)
    return r, diag, cov, r7, d7


def solve(stat, spec):
    """Two-dimensional ridge Newton step in the joint log probability."""
    r, diag, cov, r7, d7 = stat
    if not spec["pair"]:
        cov = np.zeros_like(cov)
    v = diag + np.float32(spec["ridge"])
    det = v[:, 0] * v[:, 1] - cov**2
    if (det <= 0).any():
        raise ValueError("Expected a positive definite update")
    bias = (r * v[:, ::-1] - cov[:, None] * r[:, ::-1]) / det[:, None]
    joint = np.clip(np.float32(spec["gain"]) * bias, -spec["cap"], spec["cap"])
    regular = np.clip(
        QUIET["gain"] * r7 / (QUIET["ridge"] + d7), -QUIET["cap"], QUIET["cap"]
    )
    return joint.astype("f"), regular.astype("f") * np.float32(spec["side"])


def tilt(joint, bias):
    if joint.shape != (len(joint), SCORE, 12) or bias.shape != (len(joint), 2):
        raise ValueError("Expected 12 hypotheses and 2 support biases")
    if not np.any(bias):
        return joint
    mass = joint * np.exp(bias @ DESIGN.T)[:, None, :]
    return mass / mass.sum(axis=-1, keepdims=True)


def corrected(x, bias):
    """Inference accepts only model predictions plus bounded demonstration offsets."""
    joint, regular = bias
    if x.shape != (len(x), SCORE, 27) or regular.shape != (len(x), 7):
        raise ValueError("Bad query")
    p = tilt(x[:, :, :12], joint).reshape(-1, 12)
    raw = np.zeros((len(p), 40), np.float32)
    raw[:, 12:24] = p
    raw[:, 24:36] = p
    raw[:, 36:] = x[:, :, 12:16].reshape(-1, 4)
    k = x[:, :, 16:25].copy()
    # W and jump come exclusively from Timing. The original W confidence
    # still resolves rare conflicts when both forward and back are requested.
    side = [1, 2, 3, 5, 6]
    a = k[:, :, side]
    if np.any(regular):
        k[:, :, side] = a / (a + (1.0 - a) * np.exp(-regular[:, None, side]))
    return raw, (k.reshape(-1, 9), x[:, :, 25:27].reshape(-1, 2))
