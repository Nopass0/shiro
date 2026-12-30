"""Predict scene refresh from 60 RGB change statistics. No metadata or player labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from bench.motion_pulse_cache import SOURCES, TICKS, jvm, pipe, sha
from scripts.minecraft import compile_sources
from scripts.vpt_stream import video
from shira.optim import ShiraStep

DIM = 60
HIDDEN = 16
TRAIN = ("c10/02197", "c06/02231", "c07/14094", "c08/02955", "c09/06596")
DEV = ("c06/32417", "c08/03471", "c10/00603")
CLASSES = [Path("integrations/motion/still/Delta.java"), Path("bench/StillPairs.java")]
DTYPE = np.dtype([("mode", "B"), ("live", "B"), ("diff", "B"), ("x", ">f4", (DIM,))])
WEIGHTS = Path("models/motion/still.bin")
SEED = 1025703


def rows(part):
    groups = {r["episode"]: r for p in SOURCES for r in json.loads(p.read_bytes())}
    if part not in ("train", "dev"):
        raise ValueError("unknown split")
    data = [groups[e] for e in (TRAIN if part == "train" else DEV)]
    if set(TRAIN) & set(DEV) or any(
        r["part"] != part or r["fold"] != "train" or r["bytes"] > 90_000_000
        for r in data
    ):
        raise ValueError("unexpected movie")
    return data


def key(work, row):
    version = sha(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in CLASSES))[
        :12
    ]
    return work / f"{version}-{row['sha256'][:16]}-{SEED}.npz"


def load(work, row):
    with np.load(key(work, row), allow_pickle=False) as z:
        trace = z["trace"]
        if sha(trace.tobytes()) != str(z["hash"]) or str(z["source"]) != row["sha256"]:
            raise ValueError("trace mismatch")
    if trace.dtype != DTYPE or trace.shape != (row["count"] // TICKS, TICKS - 1, 3):
        raise ValueError("collection shape")
    if (
        not np.isfinite(trace["x"]).all()
        or (trace["mode"] >= 7).any()
        or trace["mode"][..., 0].any()
    ):
        raise ValueError("invalid collection")
    if (
        trace["live"][..., 2].any()
        or (trace["mode"][..., 1] != trace["mode"][..., 2]).any()
    ):
        raise ValueError("inconsistent counterfactual")
    return trace


def collect(work):
    work.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=work) as d:
        classes = Path(d)
        compile_sources(CLASSES, classes, [])
        for row in rows("train") + rows("dev"):
            print("read", row["episode"], flush=True)
            path = key(work, row)
            if not path.exists():
                with TemporaryDirectory(dir=work) as folder:
                    movie = Path(folder) / "one.mp4"
                    video(row, movie)
                    z = pipe(
                        movie,
                        jvm(
                            classes,
                            "StillPairs",
                            row["count"],
                            SEED + int(row["sha256"][:6], 16),
                        ),
                    )
                trace = np.frombuffer(z, DTYPE).reshape(-1, TICKS - 1, 3)
                with path.open("xb") as f:
                    np.savez_compressed(
                        f, trace=trace, hash=sha(z), source=row["sha256"]
                    )
            trace = load(work, row)
            print("verified", len(trace), int(trace["live"].sum()), flush=True)


def data(work, part):
    return np.concatenate([load(work, row) for row in rows(part)], dtype=DTYPE)


def training(samples, penalty, hidden):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    # Exact equality is handled outside the network.
    use = samples["diff"] != 0
    f = samples["x"][use].astype("f")
    y = samples["live"][use].astype("f")
    m = f.mean(0)
    inv = 1 / np.maximum(0.04, f.std(0))
    x = torch.from_numpy(np.clip((f - m) * inv, -6, 6))
    t = torch.from_numpy(y[:, None])
    weight = torch.where(t > 0, 1.0, penalty)
    net = nn.Sequential(nn.Linear(DIM, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    opt = ShiraStep(net.parameters(), lr=0.009, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800, eta_min=0.0004)
    steps = []
    for step in range(800):
        idx = torch.randint(len(x), (512,))
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(x[idx]), t[idx], weight[idx]
        )
        loss.backward()
        opt.step()
        schedule.step()
        if step in (0, 200, 400, 799):
            steps.append(round(float(loss.detach()), 7))
    return [m, inv, *(v.detach().numpy().copy() for v in net.parameters())], steps


def probability(x, params):
    m, s, w, b, v, c = params
    z = np.tanh(np.clip((x - m) * s, -6, 6) @ w.T + b)
    return 1 / (1 + np.exp(-(z @ v.T + c)[..., 0]))


def investigate(record, params):
    changed = record["diff"] != 0
    gold = record["live"] != 0
    prob = probability(record["x"].astype("f"), params)

    def rate(a, b):
        return round(float(((a & b).sum()) / max(1, b.sum())), 7)

    def result(q):
        passed = changed & (prob >= q)
        old = passed[..., 2]
        good = passed[..., 1]
        clean = passed[..., 0]
        clean_reference = gold[..., 0]
        active = gold[..., 1]
        return {
            "q": q,
            "wrong_on_held": rate(old, np.ones_like(old)),
            "lost_live": rate(~good, active),
            "lost_clean": rate(~clean, clean_reference),
            "modesHELD": [rate(old, record["mode"][..., 2] == i) for i in range(1, 7)],
            "modesLIVE": [
                rate(~good, active & (record["mode"][..., 1] == i)) for i in range(1, 7)
            ],
            "misses_by_length": [
                int(((~clean) & clean_reference).sum()),
                int((~clean).all(1).sum()),
            ],
        }

    return [
        result(q)
        for q in (0.0, 0.01, 0.025, 0.05, 0.10, 0.2, 0.35, 0.5, 0.75, 0.9, 0.95, 0.99)
    ]


def encode(params, threshold):
    hidden = len(params[3])
    return (
        b"STD1"
        + hidden.to_bytes(4, "big")
        + b"".join(np.asarray(v, dtype=">f4").tobytes() for v in (*params, threshold))
    )


def decode(raw):
    if raw[:4] != b"STD1" or len(raw) < 8:
        raise ValueError("still header")
    hidden = int.from_bytes(raw[4:8], "big")
    if not 1 <= hidden <= 64:
        raise ValueError("hidden")
    if len(raw) != 8 + 4 * (2 * DIM + hidden * (DIM + 2) + 2):
        raise ValueError("size")
    values = np.frombuffer(raw[8:], dtype=">f4").astype("f")
    if not np.isfinite(values).all() or np.abs(values).max() > 256:
        raise ValueError("parameters")
    at = 0
    out = []
    for shape in ((DIM,), (DIM,), (hidden, DIM), (hidden,), (1, hidden), (1,), (1,)):
        n = int(np.prod(shape))
        out.append(values[at : at + n].reshape(shape))
        at += n
    if at != len(values) or not 0 <= out[-1][0] <= 1:
        raise ValueError("size or threshold")
    return out[:-1], float(out[-1][0])


def fit(work):
    tr = data(work, "train")
    dv = data(work, "dev")
    result = []
    models = []
    for hidden in (8, 16):
        for penalty in (1.0, 4.0, 16.0):
            model, loss = training(tr, penalty, hidden)
            scores = investigate(dv, model)
            opts = [
                i
                for i, r in enumerate(scores)
                if r["lost_clean"] <= 0.005 and r["wrong_on_held"] <= 0.02
            ]
            chosen = (
                min(
                    opts,
                    key=lambda i: (
                        scores[i]["lost_live"] + 2 * scores[i]["wrong_on_held"]
                    ),
                )
                if opts
                else None
            )
            result.append(
                {
                    "hidden": hidden,
                    "penalty": penalty,
                    "loss": loss,
                    "scores": scores,
                    "chosen": chosen,
                }
            )
            models.append(model)
            print(hidden, penalty, loss[-1], chosen, flush=True)
            for r in scores[::3]:
                print(
                    round(r["q"], 3),
                    *(
                        round(r[k], 5)
                        for k in ("wrong_on_held", "lost_live", "lost_clean")
                    ),
                    flush=True,
                )
    valid = [i for i, r in enumerate(result) if r["chosen"] is not None]

    def value(i):
        s = result[i]["scores"][result[i]["chosen"]]
        return s["lost_live"] + 2 * s["wrong_on_held"] + 3 * s["lost_clean"]

    winner = min(valid, key=value) if valid else None
    stats = {
        "train_pairs": tr.size,
        "dev_pairs": dv.size,
        "training_examples": int(tr["diff"].sum()),
        "candidates": result,
        "winner": winner,
    }
    blob = None
    if winner is not None:
        s = result[winner]
        blob = encode(models[winner], s["scores"][s["chosen"]]["q"])
        if encode(*decode(blob)) != blob:
            raise ValueError("roundtrip")
        stats.update(sha256=sha(blob), bytes=len(blob))
    return stats, blob


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--fit", type=Path)
    args = p.parse_args()
    if args.fit is None:
        collect(args.work)
    else:
        stats, blob = fit(args.work)
        with args.fit.with_suffix(".json").open("x") as o:
            json.dump(stats, o, indent=2)
            o.write("\n")
        if blob:
            with args.fit.with_suffix(".bin").open("xb") as o:
                o.write(blob)
