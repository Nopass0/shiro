"""A second test of identity for the strongest alternatives.

No features about program name, command, placement, color palette or target
position enter this network. Train pointwise and as a multiple-instance task.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.optim import optimizer

from .exemplar_fit import OUT, decide, ranks, same
from .exemplar_metric import infer

# The ranker handles spatial overlap. The second network tests shape alone.
INDEX = np.array(
    [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
    ]
)
BASE = np.fromfile("models/exemplar.bin", "<f")[:32]
RULE = json.loads(Path("reports/exemplar-fit.json").read_text())["best"]["rule"]
TOP = 12
EXPANDED_INDEX = np.r_[INDEX, np.arange(36, 52)]


class Bank:
    def __init__(self, part, wide=False, top=TOP):
        self.wide = wide
        self.focus = EXPANDED_INDEX if wide else INDEX
        tag = "wide" if wide else "twins"
        b = dict(np.load(OUT / f"{tag}-{part}.npz"))
        self.b = b
        self.n = len(b["status"])
        ix = b["ix"]
        self.scores = infer(BASE, b)
        r = ranks(b, self.scores)
        self.rank = r
        self.direct, self.hint, self.ok = decide(b, r, RULE)
        # Mask away any proposals that overlap the winner, keeping only top
        # distinct *regions* in the sense that none overlap this winner.
        region = np.where(r["direct"][:, None], b["single"], r["pos"])
        eligible = ~same(b["box"], region[ix])
        order = np.lexsort((np.arange(len(ix)), -self.scores, ix))
        order = order[eligible[order]]
        lead = np.r_[0, np.flatnonzero(np.diff(ix[order])) + 1]
        rank = np.arange(len(order)) - np.repeat(lead, np.diff(np.r_[lead, len(order)]))
        self.rivals = np.full((self.n, top), len(ix), int)
        valid = rank < top
        self.rivals[ix[order[valid]], rank[valid]] = order[valid]
        self.best = np.full(self.n, len(ix), int)
        np.minimum.at(
            self.best,
            ix,
            np.where(self.scores == r["top"][ix], np.arange(len(ix)), len(ix)),
        )
        self.x = np.vstack(
            [b["features"][:, self.focus], np.zeros((1, len(self.focus)), np.float32)]
        ).astype("f")
        self.label = np.r_[b["label"] > 0, False].astype("f")
        self.indices = np.column_stack([self.best, self.rivals])
        self.strict = (
            r["direct"] & r["match"] & r["census"] & (r["top"] >= RULE["floor"])
        )
        self.soft = (
            ~r["direct"] & r["census"] & r["take"] & (r["top"] >= RULE["suggest"])
        )
        self.truth = np.where(r["direct"], b["single_ok"], r["good"]) & b["valid"]
        self.pool = self.indices.ravel()
        self.pool = self.pool[self.pool < len(ix)]
        self.neg = self.pool[self.label[self.pool] == 0]
        self.pos = self.pool[self.label[self.pool] == 1]
        self.withheld = self.b["ambiguous"] & (self.label[self.rivals].max(axis=1) == 0)
        self.positive_groups = np.where(self.label[self.rivals].max(axis=1) > 0)[0]
        self.negative_groups = np.where(
            ~self.b["ambiguous"] & self.b["valid"] & r["match"]
        )[0]

    def logits(self, state):
        idx = self.indices
        x = self.x[idx]
        z = logits(x, state)
        z[idx == len(self.label) - 1] = -1e6
        return z[:, 0], np.max(z[:, 1:], axis=1)


def logits(x, state):
    w, b, v, c = state
    return (np.maximum(x @ w + b, 0.0) @ v + c).astype("f")


def stats(a, direct, hint, truth):
    return {
        "strong": int(np.sum(direct & truth)),
        "false_strong": int(np.sum(direct & ~truth)),
        "soft": int(np.sum(hint & truth)),
        "false_soft": int(np.sum(hint & ~truth)),
        "withheld": int(np.sum(~(direct | hint))),
        "ambiguous_chosen": int(np.sum((direct | hint) & a.b["ambiguous"])),
        "missing_chosen": int(np.sum((direct | hint) & (a.b["mode"] == "blank"))),
    }


def reader(a, state):
    top, other = a.logits(state)
    # Screen either only as veto, or also as an alternative to a hard ranker threshold.
    for policy in ["veto", "wider"]:
        direct = a.direct if policy == "veto" else a.strict & (a.rank["margin"] >= 0.12)
        for limit in [
            -5.0,
            -4.0,
            -3.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
        ]:
            d = direct & (other < limit)
            for floor in [
                -4.0,
                -2.0,
                0.0,
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                10.0,
            ]:
                h = a.hint & (top >= floor) & (other < limit)
                st = stats(a, d, h, a.truth)
                value = (
                    st["strong"]
                    + st["soft"]
                    - 24 * st["false_strong"]
                    - 11 * st["false_soft"]
                )
                yield {
                    "policy": policy,
                    "floor": floor,
                    "limit": limit,
                    "validation": st,
                    "value": value,
                }


def train(bank, hidden, method, groups, seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 317)
    x = bank.x
    mean = x[bank.pool].mean(0)
    std = x[bank.pool].std(0).clip(0.025)
    x = torch.tensor((x - mean) / std)
    y = torch.from_numpy(bank.label)
    model = nn.Sequential(
        nn.Linear(len(bank.focus), hidden), nn.ReLU(), nn.Linear(hidden, 1)
    )
    op = optimizer(method, model.parameters(), 0.0025 if method == "shira" else 0.007)
    for step in range(steps):
        k = np.r_[rng.choice(bank.pos, 128), rng.choice(bank.neg, 256)]
        out = model(x[k]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(out, y[k])
        if groups:
            # Supervise maximum over near alternatives within one image.
            rows = np.r_[
                rng.choice(bank.positive_groups, 48),
                rng.choice(bank.negative_groups, 48),
            ]
            keys = bank.rivals[rows]
            a = model(x[keys]).squeeze(-1)
            score = (
                a.masked_fill(torch.from_numpy(keys) == len(y) - 1, -40.0).max(1).values
            )
            loss = loss + groups * F.binary_cross_entropy_with_logits(
                score, y[keys].max(1).values
            )
        reg = sum(p.square().sum() for p in model.parameters())
        loss = loss + reg * 0.00004
        op.zero_grad()
        loss.backward()
        op.step()
    w, b, v, c = (p.detach().numpy() for p in model.parameters())
    w = w.T / std[:, None]
    return w, b - mean @ w, v.ravel(), c[0]


def pack(state):
    return np.concatenate([np.ravel(w) for w in state]).astype("<f").tobytes()


def read(p, h, wide=False):
    x = np.fromfile(p, dtype="<f")
    m = len(EXPANDED_INDEX if wide else INDEX) * h
    assert len(x) == m + 2 * h + 1
    return x[:m].reshape(-1, h), x[m : m + h], x[m + h : m + 2 * h], x[-1]


def assess(a, state, cfg):
    top, other = a.logits(state)
    strong = (
        a.direct if cfg["policy"] == "veto" else a.strict & (a.rank["margin"] >= 0.12)
    )
    d = strong & (other < cfg["limit"])
    h = a.hint & (top >= cfg["floor"]) & (other < cfg["limit"])
    first = stats(a, a.direct, a.hint, a.truth)
    new = stats(a, d, h, a.truth)
    rows = {}
    for mode in np.unique(a.b["mode"]):
        m = a.b["mode"] == mode
        rows[str(mode)] = {
            "n": int(m.sum()),
            "old": int(((a.direct | a.hint) & m & a.truth).sum()),
            "error_old": int(((a.direct | a.hint) & m & ~a.truth).sum()),
            "new": int(((d | h) & m & a.truth).sum()),
            "error_new": int(((d | h) & m & ~a.truth).sum()),
        }
    return {
        "n": a.n,
        "groups": len(set(a.b["group"])),
        "old": first,
        "new": new,
        "subsets": rows,
        "without_second": int(a.withheld.sum()),
        "unreadable": int((a.b["status"] < 0).sum()),
    }


def fit(wide=False):
    a = Bank("train", wide)
    b = Bank("dev", wide)
    records = []
    print(
        "train",
        a.n,
        "pairs",
        len(a.x) - 1,
        "hard pos",
        len(a.pos),
        "neg",
        len(a.neg),
        "not proposed",
        a.withheld.sum(),
        flush=True,
    )
    print("baseline", stats(b, b.direct, b.hint, b.truth), flush=True)
    for hidden in [8, 16, 32]:
        for method in ["adamw", "shira"]:
            for penalty in [0.0, 0.8, 2.0]:
                state = train(a, hidden, method, penalty, 5741, 1350)
                best = max(reader(b, state), key=lambda r: r["value"])
                cfg = dict(
                    hidden=hidden,
                    optimizer=method,
                    group_penalty=penalty,
                    steps=1350,
                    seed=5741,
                    **best,
                )
                records.append((cfg, state))
                print(
                    hidden,
                    method,
                    penalty,
                    best["value"],
                    best["validation"],
                    flush=True,
                )
    cfg, state = max(records, key=lambda pair: pair[0]["value"])
    raw = pack(state)
    report = {
        "wide": wide,
        "train": a.n,
        "candidate_pairs": len(a.x) - 1,
        "hard_positive": len(a.pos),
        "hard_negative": len(a.neg),
        "attempts": [r for r, _ in records],
        "best": cfg,
        "weights": sha256(raw).hexdigest(),
        "dev": assess(b, state, cfg),
    }
    (OUT / "foil.bin").write_bytes(raw)
    (OUT / "foil-fit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("best", cfg, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("fit", "dev", "reserve", "bootstrap"))
    p.add_argument("--wide", action="store_true")
    args = p.parse_args()
    part = args.part
    if part == "fit":
        fit(args.wide)
    else:
        d = json.loads(Path("reports/foil-fit.json").read_text())
        path = Path("models/foil.bin")
        assert sha256(path.read_bytes()).hexdigest() == d["weights"]
        cfg = d["best"]
        wide = d.get("wide", False)
        res = assess(Bank(part, wide), read(path, cfg["hidden"], wide), cfg)
        (OUT / f"foil-{part}.json").write_text(json.dumps(res, indent=2) + "\n")
        print(res)
