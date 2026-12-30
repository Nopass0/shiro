"""Fit an explicit point-or-abstain model on small real Windows controls."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.symbol_cache import cached_frame, location, plans, signature
from bench.symbol_set import summary
from shira.glyph_vocab import INDEX, NAMES
from shira.optim import optimizer, state_bytes
from shira.symbol import K, concept, features, geometry, select, values
from shira.window_features import Cue
from shira.window_point import Scorer

R = Path("models")
FIT_SEED = 2691


def read(root, split, include_base=False):
    if split not in ("train", "dev", "test"):
        raise ValueError("Expected split")
    sig = signature(R)
    engine = Scorer(R / "window_point.npz") if include_base else None
    for j, (name, _, tasks) in enumerate(plans(root, split)):
        frame, ms, gs = cached_frame(location(root, split, name), sig)
        w, h = frame.width, frame.height
        s = geometry(frame.items, (w, h)) if frame.items else None
        # Do not split a burst of frames across fitting and calibration.
        calib = sha256(("gate-" + name[:12]).encode("ascii")).digest()[0] < 52
        for q, b in tasks:
            raw = None
            if engine:
                raw, _ = engine.score(frame, Cue.parse(q))
                if include_base == "both":
                    with_icon, _ = engine.score(frame, Cue.parse("icon " + q))
            label = concept(q)

            def hits(pts, box=tuple(b), scale=(w, h)):
                uv = np.asarray(pts) / scale
                return ((box[:2] <= uv) & (uv <= box[2:])).all(-1)

            all_hit = hits(frame.points)
            valid = all_hit[frame.n : frame.end]
            row = {
                "frame": j,
                "bucket": name[:12],
                "calib": bool(calib),
                "ocr_ms": ms - gs,
                "total_ms": ms,
                "glyph_ms": gs,
                "n": len(valid),
                "q": q,
                "label": label,
                "any": bool(all_hit.any()),
                "visible": bool(valid.any()),
                "base": (0, False, False)
                if raw is None
                else (float(raw.confidence), bool(hits(raw.point)), True),
            }
            if include_base == "both":
                row["explicit"] = (
                    (0, False, False)
                    if with_icon is None
                    else (
                        float(with_icon.confidence),
                        bool(hits(with_icon.point)),
                        True,
                    )
                )
            yield row, s, valid


def make(root, split, out, baseline, bank=None):
    if split == "test":
        raise ValueError("Do not use test for fitting")
    folder = out / split
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    frames = {}
    observed = set()
    for row, s, hit in read(root, split, baseline):
        if s is not None and row["frame"] not in observed:
            frames[row["frame"]] = (s.scores, s.context)
            observed.add(row["frame"])
        if s is not None and row["label"] is not None:
            if bank is None:
                x = features(s, row["label"])
                sel = select(x)
                obs = x[sel]
            else:
                from shira.symbol import picture

                obs, sel = picture(s, row["label"], bank)
            targets = hit[sel]
            pts = s.pts[sel]
        else:
            obs = np.empty((0, 39 if bank is None else 50), np.float32)
            targets = np.empty(0, bool)
            sel = np.empty(0, int)
            pts = np.empty((0, 2), np.float32)
        count = len(sel)
        rows.append(
            (
                row,
                np.pad(obs, ((0, K - count), (0, 0))),
                np.pad(targets, (0, K - count)),
                np.pad(pts, ((0, K - count), (0, 0))),
                np.pad(sel, (0, K - count)),
                count,
            )
        )
        if len(rows) % 300 == 0:
            print(split, len(rows), flush=True)
    meta, x, y, points, local, count = zip(*rows, strict=True)
    frame = np.array([r["frame"] for r in meta])
    start = np.zeros(max(frame) + 2, np.int64)
    for f in frames:
        start[f + 1] = len(frames[f][0])
    address = np.cumsum(start)[frame, None] + np.asarray(local)
    assert x[0].shape == (K, 39 if bank is None else 50)
    np.savez(
        folder / "features.npz",
        x=np.stack(x),
        y=np.stack(y),
        points=np.stack(points),
        count=np.array(count),
        address=address,
        scores=np.concatenate([f[0] for f in frames.values()]),
        context=np.concatenate([f[1] for f in frames.values()]),
    )
    (folder / "rows.json").write_text(json.dumps(meta))
    print(split, len(rows), len(frames), np.asarray(y).any(1).sum(), flush=True)


class Rows:
    def __init__(self, root, split):
        if split not in ("train", "dev"):
            raise ValueError("test is locked")
        with np.load(root / split / "features.npz", allow_pickle=False) as f:
            self.data = {k: f[k] for k in f}
        self.meta = json.loads((root / split / "rows.json").read_bytes())
        self.frame = np.asarray([r["frame"] for r in self.meta])
        self.calib = np.asarray([r["calib"] for r in self.meta])
        self.ids = np.asarray([INDEX.get(r["label"], 0) for r in self.meta])
        self.mask = np.arange(K)[None, :] < self.data["count"][:, None]

    def features(self, table):
        x = self.data["x"]
        if table is None:
            return x
        context = np.zeros((*x.shape[:2], 2), np.float32)
        for label in np.unique(self.ids):
            which = self.ids == label
            loc = self.data["address"][which]
            for j, src in enumerate(("context", "scores")):
                context[which, :, j] = self.data[src][loc] @ table[label]
        return np.concatenate((x, context, x[:, :, :1] * context), axis=2)


def neighborhood(train, subset):
    # Directional conditional lift. Previously observed *companions*
    # of a target increase its support in a new toolbar.
    tally = np.zeros((len(NAMES), len(NAMES)), np.float64)
    count = np.zeros(len(NAMES), np.int32)
    for i in subset:
        y = train.data["y"][i]
        if not y.any():
            continue
        loc = train.data["address"][i][y]
        label = train.ids[i]
        v = train.data["context"][loc].mean(0)
        if v.sum() > 0.05:
            tally[label] += v
            count[label] += 1
    base = (tally.sum(0) + 0.3) / (tally.sum() + 0.3 * len(tally))
    ratio = (tally + 4 * base) / (tally.sum(1, keepdims=True) + 4) / base
    v = np.clip(np.log(ratio) / 3, -1, 1)
    v[:, 0] = 0
    np.fill_diagonal(v, 0)
    return v.astype(np.float32)


def objective(z, mask, y, mode="none"):
    # Add a null class with fixed score 0. Marginalize *all* valid positions.
    # Always supply one valid option even if no proposal hits the target.
    valid = z.masked_fill(~mask, -torch.inf)
    miss = ~y.any(1)
    target = z.masked_fill(~y, -torch.inf)
    extra = torch.zeros_like(z[:, 0])
    if mode == "drop":
        weights = (~miss).float()
        null = extra.masked_fill(~miss, -torch.inf)
    else:
        weights = torch.ones_like(extra)
        null = extra
    whole = torch.logsumexp(torch.cat((valid, null[:, None]), 1), 1)
    inside = torch.logsumexp(
        torch.cat((target, extra.masked_fill(~miss, -torch.inf)[:, None]), 1), 1
    )
    return ((whole - inside) * weights).sum() / weights.sum().clamp(min=1)


def raw_features(rows, x, net, which):
    points = rows.data["points"]
    n = rows.data["count"]
    data = []
    for i in which:
        if n[i] == 0:
            continue
        chosen, _, a, _ = values(net, x[i, : n[i]], points[i, : n[i]])
        data.append((a, rows.data["y"][i, chosen]))
    return data


def calibration(entries):
    a, y = zip(*entries, strict=True)
    a = np.asarray(a, np.float64)
    y = np.asarray(y, np.float64)
    penalty = np.eye(a.shape[1]) * 0.75
    penalty[0, 0] = 0.02
    beta = np.zeros(len(penalty))
    for _ in range(12):
        p = 1 / (1 + np.exp(-np.clip(a @ beta, -36, 36)))
        grad = a.T @ (p - y) + penalty @ beta
        beta -= np.linalg.solve((a.T * (p * (1 - p))) @ a + penalty, grad)
    return beta.astype(np.float32)


def fit(rows, seed, method, context, mode, epochs=22):
    torch.manual_seed(seed)
    subset = np.flatnonzero(~rows.calib & (rows.ids > 0))
    table = neighborhood(rows, subset) if context else None
    x = rows.features(table)
    mask = torch.from_numpy(rows.mask)
    y = torch.from_numpy(rows.data["y"])
    inputs = torch.from_numpy(x)
    net = nn.Sequential(nn.Linear(x.shape[2], 24), nn.SiLU(), nn.Linear(24, 1))
    opt = optimizer(method, net.parameters(), 0.006)
    curve = []
    for _ in range(epochs):
        total = 0.0
        for chunk in torch.as_tensor(subset)[torch.randperm(len(subset))].split(48):
            val = objective(net(inputs[chunk]).squeeze(-1), mask[chunk], y[chunk], mode)
            opt.zero_grad(set_to_none=True)
            val.backward()
            opt.step()
            total += val.item() * len(chunk)
        curve.append(round(total / len(subset), 5))

    params = net.state_dict()
    packed = {
        "w": params["0.weight"].numpy().T.copy(),
        "b": params["0.bias"].numpy(),
        "v": params["2.weight"].numpy()[0],
        "bias": params["2.bias"].numpy()[0],
    }
    samples = raw_features(rows, x, packed, np.flatnonzero(rows.calib & (rows.ids > 0)))
    packed["calib"] = calibration(samples)
    if context:
        packed["table"] = table
    return packed, {
        "train": len(subset),
        "calibration": len(samples),
        "epochs": epochs,
        "seed": seed,
        "method": method,
        "loss": mode,
        "context": context,
        "parameters": sum(p.numel() for p in net.parameters()),
        "state_bytes": state_bytes(opt),
        "loss_by_epoch": curve,
    }


def votes(rows, net):
    x = rows.features(net.get("table") if net else None)
    out = []
    for idx, (row, n) in enumerate(zip(rows.meta, rows.data["count"], strict=True)):
        if not n:
            out.append((False, 0.0, 0.0, 0.0, 0.0))
            continue
        matrix = x[idx, :n]
        pts = rows.data["points"][idx, :n]
        if net is None:
            j = int(np.argmax(matrix[:, 0]))
            p = float(matrix[j, 0])
            backup = float(matrix[np.abs(pts - pts[j]).max(1) >= 10, 0].max(initial=0))
        else:
            j, _, signal, backup = values(net, matrix, pts)
            p = float(1 / (1 + np.exp(-np.clip(net["calib"] @ signal, -30, 30))))
        out.append(
            (
                bool(rows.data["y"][idx, j]),
                p,
                float(matrix[j, 0]),
                backup,
                float(matrix[j, 13]),
            )
        )
    return np.array(out)


def measures(calls):
    rows = {}
    for minp in (0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995):
        hit, p, top, other, _ = np.asarray(calls).T
        ok = p >= minp if minp else np.ones(len(hit), bool)
        uncertain = (other > 0.55) & (top - other < 0.23)
        if minp:
            ok &= ~uncertain & (top > 0.25)
        got = int(hit[ok].sum())
        wrong = int(ok.sum()) - got
        rows[str(minp)] = {
            "hits": got,
            "wrong": wrong,
            "skip": len(hit) - got - wrong,
            "u": got - 12 * wrong,
        }
    return rows


def train(root, folder):
    torch.set_num_threads(1)
    train = Rows(folder, "train")
    dev = Rows(folder, "dev")
    baseline = [row["base"] for row in dev.meta]
    report = {
        "data": {part: summary(plans(root, part)) for part in ("train", "dev")},
        "baseline": {
            "point": sum(r[1] for r in baseline),
            "given": sum(r[0] >= 0.8 for r in baseline),
            "correct": sum(r[0] >= 0.8 and r[1] for r in baseline),
            "any_target": sum(r["any"] for r in dev.meta),
            "visible": sum(r["visible"] for r in dev.meta),
        },
        "argmax": measures(votes(dev, None)),
        "runs": {},
    }
    for context, mode in ((False, "none"), (True, "none"), (True, "drop")):
        for optimizer_name in ("shira", "adamw"):
            for seed in (FIT_SEED, FIT_SEED + 11, FIT_SEED + 22):
                name = f"{'row' if context else 'local'}-{mode}-{optimizer_name}-{seed}"
                start = time.process_time()
                net, detail = fit(train, seed, optimizer_name, context, mode)
                detail["cpu_s"] = round(time.process_time() - start, 3)
                np.savez(folder / (name + ".npz"), **net)
                result = votes(dev, net)
                detail["dev"] = ms = measures(result)
                report["runs"][name] = detail
                np.save(folder / (name + ".npy"), result)
                print(
                    name,
                    detail["loss_by_epoch"][-1],
                    ms["0"]["hits"],
                    [
                        (k, v["hits"], v["wrong"])
                        for k, v in ms.items()
                        if k in ("0.7", "0.85", "0.95", "0.99")
                    ],
                    flush=True,
                )
                (folder / "summary.json").write_text(
                    json.dumps(report, indent=2) + "\n"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("train", "dev", "fit"))
    p.add_argument("--prototype", action="store_true")
    args = p.parse_args()
    if args.root.resolve().is_relative_to(Path.cwd().resolve()):
        p.error("Use a private folder outside the repository")
    folder = args.root / ("appearance" if args.prototype else "trial")
    bank = None
    if args.prototype:
        from shira.symbol import normalized_bank

        bank = normalized_bank(
            np.load(args.root / "trial" / "bank.npy", allow_pickle=False)
        )
    if args.action == "fit":
        train(args.root, folder)
    else:
        make(args.root, args.action, folder, args.action == "dev", bank)
