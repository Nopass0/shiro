"""Counterfactual gain timing at several microphone-worker stalls, B-aware.

One unit is a 32 ms frame. The input of an additional native classifier
never includes the Python VAD, an estimated stall or the desired outcome.
The on-time VAD is used as a conservative censor even for delayed replays.
"""

from __future__ import annotations
import argparse
import hashlib
import json

import numpy as np

from .anticipate import infer, valid, batch, evaluate
from .onset_data import ROOT, CACHE, DEPTH
from .onset_fit import dataset
from pathlib import Path


def earliest(b, scores, cut):
    ix = np.r_[0, np.cumsum(b["size"])[:-1]]
    return np.minimum.reduceat(np.where(scores >= cut, b["tick"], 100000), ix)


def summary(b, first, older, cut, delay):
    base = b["first"]
    eligible = b["confirmed"]
    live = first < 100000
    voiced = b["pos"]
    ambient = ~voiced
    premature = voiced & live & ((first + 1) * 512 < b["start"])
    useful = eligible & ~premature & live & (first < base) & (first + 3 >= base)
    before = (
        eligible
        & ((older + 1) * 512 >= b["start"])
        & (older < base)
        & (older + 3 >= base)
    )
    # A prevoice hint is only useful up to three pre-confirmation packets.
    # A late Python response does not increase the credited width.
    old = np.where(before, older, base) + delay
    new = np.where(useful, np.minimum(first, old), old)
    added = (new < old) & eligible
    waste = live & ~useful
    distinct = ambient & live & (older == 100000)
    save = np.where(added, np.minimum(old - new, 3) * 32, 0.0)

    def dist(x):
        return (
            np.percentile(((x + 1) * 32.0 - b["start"] / 16.0)[eligible], [25, 50, 95])
            .round(2)
            .tolist()
        )

    return dict(
        stall_ms=32 * delay,
        contacts=int(eligible.sum()),
        confirmed_earlier=int(before.sum()),
        fast_hits=int(useful.sum()),
        extra=int(added.sum()),
        premature=int(premature.sum()),
        wasted=int(waste.sum()),
        without_speech=int(ambient.sum()),
        nuisance=int((ambient & live).sum()),
        only_new_noise=int(distinct.sum()),
        combined_noise=int((ambient & (live | (older < 100000))).sum()),
        old_noise=int((ambient & (older < 100000)).sum()),
        extra_time_ms=round(float(save.sum() / eligible.sum()), 4),
        prior_ms=dist(old),
        new_ms=dist(new),
        merit=round(float((save.sum() - 160 * waste.sum()) / eligible.sum()), 5),
        cut=float(cut),
    )


def scenario(source, part):
    a = dict(np.load(source / "input.npz", allow_pickle=False))
    tiny = dataset(a, part, DEPTH)
    old = batch(np.load(CACHE, allow_pickle=False), part)
    for k in ["first", "group", "start", "size", "kind", "tick"]:
        np.testing.assert_array_equal(old[k], tiny[k])
    w = dict(np.load("models/anticipate.npz", allow_pickle=False))
    ref = valid(infer(w, old["x"]), old)
    older = earliest(old, ref, w["cut"])
    z = infer(dict(np.load(source / "model.npz", allow_pickle=False)), tiny["x"])
    mask = tiny["tick"] != tiny["first"][tiny["ix"]]
    native = np.where(mask, z, -np.inf)
    return tiny, native, older


def run(root, part, cut):
    b, score, old = scenario(root, part)
    first = earliest(b, score, cut)
    return dict(
        native=evaluate(score, b, cut, True),
        conditions=[summary(b, first, old, cut, st) for st in (0, 1, 2, 4, 8)],
    )


def select(root):
    b, score, old = scenario(root, 1)
    cuts = np.unique(
        np.r_[
            np.linspace(2.0, 9.0, 281), np.float32(np.load(root / "model.npz")["cut"])
        ]
    )
    options = []
    for cand in cuts:
        first = earliest(b, score, cand)
        tests = [summary(b, first, old, cand, j) for j in (0, 1, 2, 4)]
        a = tests[0]
        if a["nuisance"] <= 2 and a["combined_noise"] <= 5 and a["premature"] == 0:
            utility = sum(x["merit"] * w for x, w in zip(tests, [0.55, 0.2, 0.15, 0.1]))
            options.append((round(utility, 4), float(cand)))
    utility, cut = max(options)
    cut = float(np.float32(cut))
    weights = (root / "onset.bin").read_bytes()[:-4] + np.float32(cut).tobytes()
    (root / "selected.bin").write_bytes(weights)
    return dict(
        dev=run(root, 1, cut),
        mixed_utility=utility,
        sha256=hashlib.sha256(weights).hexdigest(),
        threshold=cut,
        selection="at most 2 new, 5 total negative trials, no premature real starts",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    path = a.root / "policy.json"
    if not a.check:
        q = select(a.root)
        path.write_text(json.dumps(q, indent=2) + "\n")
    else:
        q = json.loads(path.read_bytes())
        assert (
            hashlib.sha256((a.root / "selected.bin").read_bytes()).hexdigest()
            == q["sha256"]
        )
        (a.root / "test.json").write_text(
            json.dumps(run(a.root, 2, q["threshold"]), indent=2) + "\n"
        )
    print(q["threshold"], q["mixed_utility"], q["dev"]["conditions"][0])
