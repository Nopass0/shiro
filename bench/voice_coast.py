"""Teacher-student mapping between internal and sentence-ending letter contexts.

The cl15 encoder is shared and frozen. The regression operates on the final
six letters and boundary position only. Its scalar time axis is independent
of the waveform. No next-word IDs or access to the original reference at test.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from bench.voice_challenge import canonical
from bench.voice_clock import ROOT, digest
from bench.voice_coast_fit import KEYS, SEED, TAIL, D
from bench.voice_links import save
from shira.mel_emphasis import SOURCE
from shira.mel_links import ramp

WIDTH = 48
BATCH = 48
STEPS = 1860


def features(ids, hints, latent, prior, active, pause):
    """Clipped vectors, explicit positions, and requested type of boundary."""
    n, m = ids.shape
    if m != TAIL or latent.shape != (n, TAIL, D):
        raise ValueError("expected seven paired positions")
    shape = (n, m)
    constant = np.ones(shape, "f")
    strong = hints[..., 2]
    k = np.arange(m)
    stress = (k * strong * active).max(1, keepdims=True)
    cumulative = np.cumsum(hints[..., 1] * active, axis=1)
    offset = np.eye(m, dtype="f")
    index = np.eye(40, dtype="f")
    phones = index[ids % 40]
    spans = np.clip(np.expm1(np.clip(prior + 2, 0, 4.2)) * 1.09, 0.0, 35.0)
    char = np.stack(
        (
            active,
            active.sum(1, keepdims=True) * constant / 7.0,
            (k[None] - stress) / 5.0,
            (cumulative[:, -1:] - cumulative) / 3.0,
            prior,
            spans / 12.0,
            np.exp(-spans / 4.0),
            ramp((spans - 8.0) / 7.0),
            np.minimum(1.0, (k[None] + 3.0) / 8.0) * constant,
            pause[:, None] * constant,
            1.0 - pause[:, None] * constant,
        ),
        axis=-1,
    ).astype("f")
    return np.concatenate(
        [
            np.clip(latent, -3.0, 3.0) * 0.42,
            hints,
            np.broadcast_to(offset, (n, m, m)),
            char,
            phones,
        ],
        axis=2,
    ).astype("f")


def targets(rows):
    d = rows["d"]
    base = rows["student"].astype("f")
    observed = np.log1p(rows["observed"].astype("f") / 1.09) - 2
    delta = rows["target"].astype("f") - base
    acoustic = rows["teacher_d"].astype("f")
    teacher = 0.60 * (acoustic - d) + 0.40 * (observed - d)
    teacher[:, -1] = observed[:, -1] - d[:, -1]
    goal = np.concatenate([delta, np.clip(teacher, -1.5, 1.5)[..., None]], axis=2)
    return goal.astype("f")


def unpack(raw, mask):
    return {k: raw[k][mask] for k in KEYS}


def reader(a):
    with np.load(a.cache, allow_pickle=False) as z:
        raw = dict(z)
    if (
        raw["source"].item() != SOURCE
        or raw["profile"].item() != digest(a.base / "voice_profile.npz")
        or raw["manifest"].item() != digest(a.root / "cl15/report.json")
    ):
        raise ValueError("incompatible source")
    n = len(raw["ids"])
    if not n or (raw["ids"] < 0).any() or (raw["ids"] >= 80).any():
        raise ValueError("invalid source positions")
    for k in ("student", "target", "d", "teacher_d", "active", "observed", "db"):
        if not np.isfinite(raw[k]).all() or len(raw[k]) != n:
            raise ValueError("mismatched training arrays")
    normalized = {canonical(s) for s in raw["short"]}
    if len(normalized) != n or set(raw["split"]) != {"train", "valid"}:
        raise ValueError("invalid partition")
    return raw


def design(data, pause=None):
    if pause is None:
        pause = data["mark"] == ","
    return features(
        data["ids"],
        data["hints"],
        data["student"].astype("f"),
        data["d"],
        data["active"],
        pause.astype("f"),
    )


def predict(params, x):
    def layer(k, v):
        return v @ params[k + ".weight"].T + params[k + ".bias"]

    u = np.tanh(layer("input", x))
    z = np.pad(u, ((0, 0), (1, 1), (0, 0)))
    wide = np.concatenate([z[:, :-2], u, z[:, 2:]], axis=-1)
    secondary = u + 0.78 * np.tanh(layer("context", wide))
    return layer("output", secondary)


def digest_params(params):
    return hashlib.sha256(
        b"".join(params[k].tobytes() for k in sorted(params))
    ).hexdigest()


def fit(data, steps):
    import torch
    from torch import nn
    from torch.nn import functional

    from shira.optim import ShiraStep

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(1)
    x = torch.from_numpy(design(data))
    y = torch.from_numpy(targets(data))
    w = torch.from_numpy(data["active"]) * torch.tensor(
        [0.12, 0.25, 0.48, 0.66, 0.91, 1.0, 0.91]
    )
    word = torch.ones(TAIL)
    word[-1] = 0.12

    class Coast(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(x.shape[-1], WIDTH)
            self.context = nn.Linear(WIDTH * 3, WIDTH)
            self.output = nn.Linear(WIDTH, D + 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, t):
            v = torch.tanh(self.input(t))
            extended = functional.pad(v, (0, 0, 1, 1))
            wide = torch.cat([extended[:, :-2], v, extended[:, 2:]], 2)
            return self.output(v + 0.78 * torch.tanh(self.context(wide)))

    model = Coast()
    opt = ShiraStep(model.parameters(), lr=0.0038, cap=0.88, weight_decay=0.014)
    pool = [np.flatnonzero(data["kind"] == g) for g in ("vowel", "pair", "stop")]
    order = (20, 14, 14)
    trace = []
    for i in range(steps):
        idx = np.concatenate(
            [rng.choice(k, t) for k, t in zip(pool, order, strict=True)]
        )
        if len(idx) != BATCH:
            raise ValueError
        chosen = x[idx].clone()
        chosen[:, :, :D] += torch.randn_like(chosen[:, :, :D]) * 0.013
        pred = model(chosen)
        lh = functional.smooth_l1_loss(
            pred[..., :D], y[idx, :, :D], reduction="none", beta=0.24
        ).mean(2)
        ld = functional.smooth_l1_loss(
            pred[..., -1], y[idx, :, -1], reduction="none", beta=0.23
        )
        err = (w[idx] * (lh + 0.21 * ld * word)).sum() / w[idx].sum()
        if i % 100 == 0:
            trace.append(float(err.detach()))
            if i % 400 == 0:
                print("fit", i, trace[-1], flush=True)
        opt.param_groups[0]["lr"] = (
            0.0038
            * min(1.0, (i + 9) / 56)
            * (0.22 + 0.78 * 0.5 * (1 + np.cos(np.pi * i / steps)))
        )
        opt.zero_grad(set_to_none=True)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        state = {k: v.numpy().copy() for k, v in model.state_dict().items()}
        test = x[:21]
        np.testing.assert_allclose(
            predict(state, test.numpy()), model(test).numpy(), atol=8e-6
        )
    return state, trace


def evaluate(train, valid, w):
    mask = valid["active"] > 0
    mask[:, -1] = False
    design0 = design(valid)
    pred0 = predict(w, design0)
    comma = predict(w, design(valid, np.ones(len(mask), bool)))
    space = predict(w, design(valid, np.zeros(len(mask), bool)))
    target = targets(valid)[:, :, :D]
    unseen = ~np.isin(valid["word"], train["word"])
    groups = {
        "all": np.ones(len(mask), bool),
        "unseen_word": unseen,
        "comma": valid["mark"] == ",",
        "space": valid["mark"] == " ",
        **{k: valid["kind"] == k for k in ("vowel", "pair", "stop")},
    }
    result = {}
    for k, tags in groups.items():
        if not tags.any():
            continue

        def measure(p, subset=tags):
            lab = mask & subset[:, None]
            delta = np.abs(p[:, :, :D] - target)
            clocks = np.maximum(
                1.0, np.expm1(np.clip(valid["d"] + p[:, :, -1] + 2, 0, 4.2)) * 1.09
            )
            duration = np.abs(clocks - valid["observed"])
            return [
                round(float(a), 6)
                for a in (
                    np.mean(delta[lab]),
                    np.mean(delta[subset, -2]),
                    np.mean(duration[lab]),
                    np.mean(duration[subset, -2]),
                )
            ]

        result[k] = {
            "turns": int(tags.sum()),
            "identity": measure(np.zeros_like(pred0)),
            "predict": measure(pred0),
            "comma": measure(comma),
            "space": measure(space),
        }
    return result


def run(a):
    raw = reader(a)
    train = unpack(raw, raw["split"] == "train")
    valid = unpack(raw, raw["split"] == "valid")
    w, t = fit(train, a.steps)
    report = {
        "source": SOURCE,
        "profile": raw["profile"].item(),
        "cache": digest(a.cache),
        "manifest": raw["manifest"].item(),
        "seed": SEED,
        "steps": a.steps,
        "batch": BATCH,
        "optimizer": "ShiraStep",
        "train": len(train["ids"]),
        "dev": len(valid["ids"]),
        "unique_training_words": len(set(train["word"])),
        "params": sum(v.size for v in w.values()),
        "weights": digest_params(w),
        "trace_100": t,
        "columns": [
            "representation_mae",
            "last_mae",
            "clock_mae_frames",
            "last_mae_frames",
        ],
        "valid": evaluate(train, valid, w),
    }
    np.savez(a.weights, **w)
    save(a.out, report)
    print(report["valid"]["all"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path("models"))
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_coast_fit.json"))
    p.add_argument("--steps", type=int, default=STEPS)
    run(p.parse_args())


if __name__ == "__main__":
    main()
