"""Fit a short-history visual jump policy through the exact probabilistic cooldown."""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from bench import motion_impulse_cache as data
from bench import motion_impulse_dev as baseline
from bench import motion_impulse_fit as frozen
from bench import motion_pulse_fit as pulse
from shira.optim import ShiraStep, state_bytes

SOURCE = Path("bench/motion_takeoff.cpp")
TICKS = pulse.TICKS
CHANNELS = (0, 4, 5, 22, 26, 31, 32, 33, 34, 35, 39, 40, 42, 43, 44, 45, 46, 47)
LAGS = 9
INPUT = 25
HIDDEN = 32
HEAD = 10
STEPS = 600
CHECKPOINTS = (180, 360, 600)
SEEDS = (2907, 2908, 2909)
CONFIGS = (
    # onset term, support sensitivity, idle cost, auxiliary BCE, dropout
    (0.5, 0.25, 0.75, 0.5, 0.10),
    (0.25, 0.25, 0.75, 0.5, 0.10),
    (0.25, 0.40, 1.0, 0.75, 0.10),
    (0.35, 0.50, 1.0, 0.75, 0.25),
    (0.5, 0.25, 1.5, 1.0, 0.20),
    (1.0, 0.50, 0.75, 1.25, 0.10),
)


def kernel(root):
    """Compile a CPU-only autograd function. Saved tensors stay owned by torch."""
    output = root / "takeoff.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(SOURCE),
            "-o",
            str(output),
        ],
        check=True,
    )
    native = ctypes.CDLL(str(output.resolve())).shiro_guard
    native.argtypes = [ctypes.c_int, ctypes.c_int, *([ctypes.c_void_p] * 8)]
    native.restype = ctypes.c_int

    class Guard(torch.autograd.Function):
        @staticmethod
        def forward(ctx, p, support):
            if (
                p.shape != support.shape
                or p.ndim != 2
                or p.shape[0] < 1
                or not 1 <= p.shape[1] <= TICKS
                or support.requires_grad
                or any(
                    v.dtype != torch.float32 or v.device.type != "cpu"
                    for v in (p, support)
                )
            ):
                raise ValueError(
                    "CPU float32 batch, binary non-trainable support, 1..160 ticks"
                )
            p, support = p.contiguous(), support.contiguous()
            if not bool(
                ((p >= 0) & (p <= 1) & ((support == 0) | (support == 1))).all()
            ):
                raise ValueError("Invalid probability or support")
            arrays = [p, support, *[torch.empty_like(p) for _ in range(3)]]
            if native(*p.shape, *(a.data_ptr() for a in arrays), None, None, None):
                raise ValueError("Guard rejected trajectory")
            ctx.save_for_backward(*arrays)
            return arrays[2], arrays[3]

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, delta_start, delta_held):
            arrays = [
                *ctx.saved_tensors,
                delta_start.contiguous(),
                delta_held.contiguous(),
                torch.zeros_like(ctx.saved_tensors[0]),
            ]
            if native(*arrays[0].shape, *(a.data_ptr() for a in arrays)):
                raise ValueError("Guard rejected derivative")
            return arrays[-1], None

    return Guard.apply


def recent(z, selected):
    """Nine newest accepted observations. The indices of hidden frames never enter."""
    x, _, _, _ = pulse.implementation(z)
    if z.shape != selected.shape or z.shape[-1] != TICKS:
        raise ValueError("Fresh observation alignment")
    fresh = z["age"] == 0
    indices = np.full((*selected.shape, LAGS), -1, dtype=np.int16)
    for t in range(TICKS):
        prior = indices[..., t - 1, :]
        indices[..., t, 0] = np.where(fresh[..., t], t, prior[..., 0])
        indices[..., t, 1:] = np.where(
            fresh[..., t, None], prior[..., :-1], prior[..., 1:]
        )
    at = indices[selected]
    if len(at) and np.any(at[:, 0] < 0):
        raise ValueError("No accepted input")
    where = np.where(selected)
    location = (*[i[:, None] for i in where[:-1]], np.maximum(at, 0))
    age = (where[-1][:, None] - at).astype("f")
    values = x[location]
    obs = np.concatenate(
        [
            values[..., :43],
            values[..., 129:],
            z["camera"][location].astype("f"),
            age[..., None],
        ],
        axis=-1,
    )[..., CHANNELS].copy()
    obs[at < 0] = np.nan
    obs[..., [5, 12, 16]] = np.abs(obs[..., [5, 12, 16]])
    # Average old logits, flow and confidence in physical ticks. The newest
    # frame is already an explicit input. A short history decays toward zero.
    hist = obs[:, 1:, :]
    dy = hist[..., 6]
    features = np.stack(
        (hist[..., 1], hist[..., 4], dy, hist[..., 7], np.abs(dy)), axis=-1
    )
    weight = np.exp(-hist[..., 17] / 5)
    pooled = np.nansum(features * weight[..., None], axis=1)
    pooled /= np.maximum(1.0, np.nansum(weight, axis=1, keepdims=True))
    return np.concatenate((obs[:, 0], pooled), axis=-1)


def context(z):
    raw, prev, before, side = baseline.apply(z, baseline.OUTPUT.read_bytes())
    _, rare, _, _ = pulse.implementation(z)
    use = rare & ((prev[..., 0] > 0) | (raw[..., 4] > 0))
    use[..., : frozen.WAIT - 1] = False
    extra = np.stack([prev[..., 4][use], before[..., 4][use]], axis=1)
    features = np.concatenate((recent(z, use), extra), axis=1)
    if features.shape != (int(use.sum()), INPUT) or not np.isfinite(features).all():
        raise ValueError("Incomplete history")
    return raw, prev, before, side, use, features


def onset(jump):
    first = np.zeros_like(jump, dtype=bool)
    first[..., 1:] = jump[..., 1:] & ~jump[..., :-1]
    return first


def imminent(edge):
    soon = edge.copy()
    for d in (1, 2):
        soon[..., :-d] |= edge[..., d:]
    return soon


def examples(z, y, stable):
    _, prev, before, side, ok, inputs = context(z)
    turn = pulse.sign(y[:, None, :, -1])
    jump = y[:, None, :, 4] > 0
    walk = y[:, None, :, 0] > 0
    truth = walk & jump & (turn != 0)
    edge = onset(jump)
    rest = ~(jump | walk | (turn != 0))
    joint = (side != 0) & (prev[..., 0] > 0)
    columns = (
        ok,
        stable[:, None, :],
        edge,
        imminent(edge),
        jump,
        walk,
        truth,
        rest,
        joint,
        side == turn,
        before[..., 4],
        prev[..., 4],
    )
    labels = np.stack([np.broadcast_to(v, ok.shape) for v in columns], axis=-1).astype(
        "f"
    )
    x = np.zeros((*ok.shape, INPUT), dtype="f")
    x[ok] = inputs
    return x.reshape(-1, TICKS, INPUT), labels.reshape(-1, TICKS, len(columns))


def corpus(root):
    batches = []
    for row in data.cache.known("train"):
        z, y, stable = data.load(root, row)
        batches.append(examples(z[:, 1:4], y, stable))
    x, y = [np.concatenate(v) for v in zip(*batches, strict=True)]
    return (
        x,
        y,
        {
            "episodes": len(batches),
            "windows": len(x) // 3,
            "ticks": TICKS * len(x) // 3,
            "human_jump_starts": int(y[..., 2].sum() / 3),
            "eligible_observations": int(y[..., 0].sum()),
            "inputs": data.cache.sha(x.tobytes()),
            "targets": data.cache.sha(y.tobytes()),
        },
    )


def cost(actions, labels, values, params):
    onset_weight, blend, penalty, aux, _ = params
    ok, ground, edge, soon, jump, walk, triple, rest, joint, good, old, prior = (
        labels.unbind(-1)
    )
    usable = ok > 0
    p = old.clone()
    p[usable] = torch.sigmoid(values[:, 0] + (old[usable] - 0.5) * 2)
    # The controller cannot see the support vector. It is only passed to the
    # actuator during training, after every forecast is fixed.
    starts, down = actions(
        torch.cat([p, p]), torch.cat([torch.ones_like(ground), ground])
    )
    start, press = starts.view(2, -1, TICKS), down.view(2, -1, TICKS)
    mix = torch.tensor([1.0 - blend, blend])

    def f1(pred, truth, correct=1, den=None):
        if den is None:
            den = truth
        return (
            mix
            * (
                2
                * (pred * truth * correct).sum((1, 2))
                / (pred.sum((1, 2)) + den.sum() + 0.001)
            )
        ).sum()

    loss = -(
        f1(press, jump)
        + 1.2 * f1(press * joint, triple, good)
        + onset_weight * (0.5 * f1(start, edge) + f1(start, soon, den=edge))
    )
    loss += penalty * (press * rest).sum() / (2 * ok.sum() + 1)
    target = torch.stack(
        [old, jump, walk, triple * good, edge, soon, ground, rest, prior], -1
    )
    return loss + aux * nn.functional.binary_cross_entropy_with_logits(
        values[:, 1:], target[usable]
    )


def learn(x, t, guard, params, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    selected = x[t[..., 0] > 0]
    mean = selected.mean(0)
    scale = 1 / np.maximum(0.1, selected.std(0))
    batch = torch.from_numpy(np.clip((x - mean) * scale, -5, 5))
    labels = torch.from_numpy(t)
    net = nn.Sequential(
        nn.Linear(INPUT, HIDDEN),
        nn.Tanh(),
        nn.Dropout(params[-1]),
        nn.Linear(HIDDEN, HEAD),
    )
    opt = ShiraStep(net.parameters(), lr=0.005, weight_decay=0.005)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0005)
    costs = []
    for step in range(1, STEPS + 1):
        ix = torch.randint(len(x), (96,))
        y = labels[ix]
        opt.zero_grad()
        loss = cost(guard, y, net(batch[ix][y[..., 0] > 0]), params)
        loss.backward()
        opt.step()
        lr.step()
        if step in CHECKPOINTS or step in (1, 20, 50):
            costs.append([step, round(float(loss.detach()), 7)])
        if step in CHECKPOINTS:
            # The nine auxiliary heads have no role at prediction time.
            a, b, w, c = [value.detach().numpy().copy() for value in net.parameters()]
            values = [mean, scale, a, b, w[0], c[:1]]
            yield (
                step,
                values,
                {
                    "seed": seed,
                    "steps": step,
                    "loss": costs.copy(),
                    "parameters": sum(v.numel() for v in net.parameters()),
                    "deployed_parameters": sum(v.size for v in values[2:]),
                    "moment_bytes": state_bytes(opt),
                    "sha256": data.cache.sha(b"".join(v.tobytes() for v in values)),
                },
            )


def fit(root, destination):
    destination.mkdir(parents=True, exist_ok=False)
    x, t, info = corpus(root)
    print(info, flush=True)
    runs = []
    with TemporaryDirectory(dir=destination) as d:
        guard = kernel(Path(d))
        for i, params in enumerate(CONFIGS):
            for seed in SEEDS:
                for step, weights, record in learn(x, t, guard, params, seed):
                    record.update(model=i, config=params)
                    runs.append(record)
                    with (destination / f"{i}-{seed}-{step}.npz").open("xb") as f:
                        np.savez(f, *weights)
                print(i, seed, runs[-1]["sha256"][:12], flush=True)
    with (destination / "fit.json").open("x") as f:
        json.dump({**info, "runs": runs}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    fit(args.cache, args.target)
