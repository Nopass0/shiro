"""Train seven-position text corrections through the frozen cl15 acoustic head.

The target is the observed log-mel of a voiced word and its quiet margin in
a longer synthetic training utterance. Duration learning uses forced letter
alignments. Evaluation still requires ordinary free-clock, decoded speech.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench import voice_coast as coast
from bench.voice_clock import ROOT, digest
from bench.voice_coast_decode import load
from bench.voice_coast_fit import BASE, SEED, D
from bench.voice_coda_targets import LEFT, WINDOW, geometry
from bench.voice_links import save
from scripts.speech_shards import restore
from shira.mel_emphasis import SOURCE
from shira.mel_model import load as frozen
from shira.optim import ShiraStep

BATCH = 16
STEPS = 1800
# The first two characters determine context but are not modified.
TAPER = (0.0, 0.0, 0.14, 0.45, 0.8, 1.0, 0.78)


class Coda(nn.Module):
    def __init__(self, width, weights):
        super().__init__()
        h = coast.WIDTH
        self.input = nn.Linear(width, h)
        self.context = nn.Linear(h * 3, h)
        self.output = nn.Linear(h, D + 1)
        self.load_state_dict(
            {k: torch.from_numpy(v.copy()) for k, v in weights.items()}
        )

    def forward(self, x):
        z = torch.tanh(self.input(x))
        v = F.pad(z, (0, 0, 1, 1))
        wide = torch.cat((v[:, :-2], z, v[:, 2:]), 2)
        return self.output(z + 0.78 * torch.tanh(self.context(wide)))


def tensors(cache, path, raw):
    with np.load(path, allow_pickle=False) as z:
        if z["archive"].item() != digest(cache):
            raise ValueError("mismatched timing cache")
        observed, region = z["targets"], z["region"]
    if (
        observed.shape != (len(raw["ids"]), WINDOW, 100)
        or observed.dtype != np.uint8
        or region.shape != observed.shape[:2]
    ):
        raise ValueError("invalid reference spectra")
    idx, phase, mask = map(
        np.stack, zip(*(geometry(d) for d in raw["observed"]), strict=True)
    )
    if not np.all(mask >= region) or not np.all(region[:, LEFT - 1]):
        raise ValueError("targets outside active interval")
    design = coast.design(raw, np.ones(len(raw["ids"]), bool))
    return {
        k: torch.from_numpy(v)
        for k, v in {
            "target": observed,
            "region": region,
            "phase": phase,
            "idx": idx,
            "mask": mask[..., None],
            "student": raw["student"].astype("f"),
            "active": raw["active"],
            "x": design,
            "source": raw["d"],
            "dur": raw["observed"].astype("f"),
        }.items()
    }


def select(data, ids):
    values = {k: v[ids] for k, v in data.items()}
    values["target"] = torch.from_numpy((restore(values["target"].numpy()) + 2) * 0.5)
    return values


def model_spectrum(net, h, rows):
    raw = net.condition(h, rows["idx"], rows["phase"], rows["mask"])[1]
    return raw.reshape(-1, WINDOW, 100)


def bands(x):
    return x.reshape(*x.shape[:2], 20, 5).mean(-1)


def power(x):
    return torch.logsumexp(4 * x - 4, dim=2)


def geometry_loss(pred, target, rows):
    """Match phonetic envelope, frame contrast and the local energy decay."""
    valid = rows["region"].float()
    time = torch.arange(WINDOW, dtype=pred.dtype) - LEFT
    core = (time >= -17) & (time <= 4)
    weight = valid * (0.10 + 0.9 * core) * (0.15 + 0.85 * (rows["idx"] >= 3))
    wp = weight[:, 1:] * weight[:, :-1]
    u, v = bands(pred), bands(target)
    contour = (u - v).abs().mean(2)
    level = F.smooth_l1_loss(power(pred), power(target), beta=1.2, reduction="none")
    # Target spectral changes between consecutive frames, not just power.
    detail = F.smooth_l1_loss(
        torch.diff(u, dim=1), torch.diff(v, dim=1), beta=0.20, reduction="none"
    ).mean(-1)
    pixel = (pred - target).abs().mean(-1)
    scale = weight.sum().clamp_min(1.0)
    main, shape, envelope = (
        (weight * loss).sum() / scale for loss in (pixel, contour, level)
    )
    difference = (wp * detail).sum() / wp.sum().clamp_min(1.0)
    return main, shape, envelope, difference


def change(base, pred, rows):
    taper = pred.new_tensor(TAPER) * rows["active"]
    delta = pred[:, :, :D] * taper[..., None]
    return base + delta, delta


def loss(net, model, rows):
    forecast = model(rows["x"])
    base = rows["student"]
    shifted, delta = change(base, forecast, rows)
    p = model_spectrum(net, shifted, rows)
    main, shape, level, contrast = geometry_loss(p, rows["target"], rows)
    # Hold the onset of the final word close to unmodified cl15.
    with torch.no_grad():
        before = model_spectrum(net, base, rows)
    protect = rows["region"] * (rows["idx"] <= 2)
    start = (protect * (p - before).abs().mean(-1)).sum() / protect.sum().clamp_min(1.0)
    target = torch.log1p(rows["dur"] / 1.09) - 2
    prior = rows["source"]
    clock = F.smooth_l1_loss(
        forecast[:, :, -1], target - prior, reduction="none", beta=0.2
    )
    m = delta.new_tensor((0.1, 0.2, 0.45, 0.8, 1.0, 1.0, 0.1)) * rows["active"]
    d = (clock * m).sum() / m.sum()
    # Never regress toward the continuation's next character explicitly.
    shrink = delta.square().mean()
    objective = (
        0.50 * main
        + 0.85 * shape
        + 0.044 * level
        + 0.27 * contrast
        + 0.55 * start
        + 0.06 * shrink
        + 0.10 * d
    )
    return objective, (main, shape, level, contrast, start, d, shrink)


def evaluate(net, data, model, selection, initial):
    values = []
    for start in range(0, len(selection), 32):
        subset = selection[start : start + 32]
        sample = select(data, subset)
        original = sample["student"]
        baseline = model_spectrum(net, original, sample)
        pred = model(sample["x"])
        hidden, _delta = change(original, pred, sample)
        updated = model_spectrum(net, hidden, sample)
        ref = sample["target"]
        groups = []
        options = [(baseline, torch.zeros_like(pred)), (updated, pred)]
        if initial is not None:
            p = initial(sample["x"])
            h, _ = change(original, p, sample)
            options.append((model_spectrum(net, h, sample), p))
        for form, config in options:
            main, shape, level, detail = geometry_loss(form, ref, sample)
            d = (
                torch.expm1((sample["source"] + 2 + config[:, :, -1]).clamp(0, 4.2))
                * 1.09
            )
            diff = (d[:, -2] - sample["dur"][:, -2]).abs().mean()
            groups.append(
                [float(t) for t in (main * 2, shape * 2, level, detail * 2, diff)]
            )
        values.append((groups, len(subset)))
    total = np.average([v for v, n in values], weights=[n for v, n in values], axis=0)
    return {
        name: np.round(v, 6).tolist()
        for name, v in zip(("original", "acoustic", "transfer"), total)
    }


def fit(a, raw, net, weights, data):
    rng = np.random.default_rng(SEED + 111)
    torch.manual_seed(SEED + 111)
    width = data["x"].shape[2]
    model = Coda(width, weights)
    initial = Coda(width, weights).requires_grad_(False)
    opt = ShiraStep(model.parameters(), lr=a.lr, cap=0.82, weight_decay=0.01)
    train = raw["split"] == "train"
    valid = raw["split"] == "valid"
    pools = [
        np.flatnonzero(train & (raw["kind"] == k)) for k in ("pair", "vowel", "stop")
    ]
    history = []
    for step in range(a.steps):
        ids = np.concatenate(
            [rng.choice(pool, n) for pool, n in zip(pools, (4, 6, 6), strict=True)]
        )
        assert len(ids) == BATCH
        sample = select(data, ids)
        sample["x"][:, :, :D] += torch.randn_like(sample["x"][:, :, :D]) * 0.012
        value, terms = loss(net, model, sample)
        if step % 100 == 0 or step == a.steps - 1:
            history.append(
                [step, *[round(float(t.detach()), 7) for t in (value, *terms)]]
            )
            print("step", step, history[-1][1:4], flush=True)
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (step + 10) / 70)
            * (0.20 + 0.80 * 0.5 * (1 + np.cos(np.pi * step / a.steps)))
        )
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.6, error_if_nonfinite=True)
        opt.step()
    state = {k: t.detach().numpy().copy() for k, t in model.state_dict().items()}
    unseen = ~np.isin(raw["word"], raw["word"][train])
    groups = {
        "all": valid,
        "unseen_word": valid & unseen,
        **{k: valid & (raw["kind"] == k) for k in ("pair", "vowel", "stop")},
    }
    with torch.no_grad():
        sampled = data["x"][:14]
        np.testing.assert_allclose(
            coast.predict(state, sampled.numpy()), model(sampled).numpy(), atol=1e-5
        )
        summary = {
            k: {
                "turns": int(mask.sum()),
                **evaluate(net, data, model, np.flatnonzero(mask), initial),
            }
            for k, mask in groups.items()
        }
    return state, history, summary


def run(a):
    torch.set_num_threads(1)
    if digest(a.model) != SOURCE:
        raise ValueError("requires frozen cl15")
    raw = coast.reader(a)
    weights = load(a.start, a.source)
    net = frozen(a.model).requires_grad_(False)
    data = tensors(a.cache, a.targets, raw)
    state, history, valid = fit(a, raw, net, weights, data)
    np.savez(a.weights, **state)
    report = {
        "source": SOURCE,
        "seed": SEED + 111,
        "train": int((raw["split"] == "train").sum()),
        "observations": digest(a.targets),
        "cache": digest(a.cache),
        "transfer": coast.digest_params(weights),
        "weights": coast.digest_params(state),
        "params": sum(v.size for v in state.values()),
        "optimizer": "ShiraStep",
        "steps": a.steps,
        "batch": BATCH,
        "lr": a.lr,
        "taper": TAPER,
        "columns": [
            "log_mel_mae",
            "band_mae",
            "energy_huber",
            "delta_huber_scaled",
            "last_clock_mae_frames",
        ],
        "validation": "Forced time with the original synthetic training alignment. Disjoint prefixes. No free text or ASR feedback.",
        "history_columns": [
            "step",
            "total",
            "main",
            "shape",
            "level",
            "contrast",
            "start",
            "duration",
            "regularizer",
        ],
        "history": history,
        "valid": valid,
    }
    save(a.out, report)
    print(valid["all"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--source", type=Path, default=Path("reports/voice_coast_fit.json"))
    p.add_argument("--model", type=Path, default=BASE)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_coda_fit.json"))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--lr", type=float, default=0.0012)
    run(p.parse_args())


if __name__ == "__main__":
    main()
