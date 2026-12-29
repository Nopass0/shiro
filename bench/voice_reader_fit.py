"""Offline cl15 frame recognizer with a differentiable CTC objective.
No language model. Learns to read short context from local teacher mels.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bench.voice_clock import ROOT, digest
from shira.optim import ShiraStep
from shira.pronounce import ALPHABET

WORK = Path("runs/voice-reader")
REFERENCE = ROOT / "cl15/report.json"
characters = "_" + ALPHABET.replace("ё", "") + " "
SYMS = {c: i for i, c in enumerate(characters)}


def align(t, d):
    """Combine punctuation into spaces, never emit a separate accent symbol."""
    keep = []
    for c, x in zip(t.replace("ё", "е"), d, strict=True):
        if c == "+":
            if x:
                raise ValueError("spoken accent")
            continue
        idx = SYMS.get(c, SYMS[" "])
        if idx == SYMS[" "] and (not keep or keep[-1][0] == idx):
            if keep:
                keep[-1] = (idx, keep[-1][1] + int(x))
            continue
        keep.append((idx, int(x)))
    if not keep:
        raise ValueError("expected at least one letter")
    if keep[-1][0] == SYMS[" "]:
        extra = keep.pop()[1]
        keep[-1] = (keep[-1][0], keep[-1][1] + extra)
    return np.array(keep, dtype="i4")


def rows():
    from bench.voice_clock import entries

    source = json.loads(REFERENCE.read_text(encoding="utf-8"))["shards"]
    for group, split, style, r in entries(ROOT, source):
        if r["alignment"] < 0.65 or r["cer"] > 0.065:
            continue
        seq = align(r["stress"], r["dur"])
        n = len(seq)
        w = len(r["mel"])
        if not (5 <= n <= 104 and 48 <= w <= 720 and seq[:, 1].sum() == w):
            continue
        if n + sum(seq[1:, 0] == seq[:-1, 0]) >= w // 2:
            continue
        a = r["mel"]
        y = (a[:, ::2].astype("u2") + a[:, 1::2].astype("u2") + 1) // 2
        yield (
            split,
            style,
            y.astype("u1"),
            seq[:, 0].astype("u1"),
            seq[:, 1].astype("u2"),
        )


def collect(work):
    """Filter and compress to 50 adjacent-bin means per frame, in 1024-turn shards."""
    work.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    shard = 0
    batch = []
    total = Counter()

    def push(batch, ix):
        if not batch:
            return
        split, style, y, ids, d = zip(*batch)
        lens = np.array([[len(x), len(t)] for x, t in zip(y, ids)], "u2")
        path = work / f"z{ix:04d}.npz"
        np.savez(
            path,
            valid=np.array([s == "valid" for s in split]),
            lens=lens,
            style=style,
            mel=np.concatenate(y),
            ids=np.concatenate(ids),
            dur=np.concatenate(d),
        )
        print(
            "saved",
            ix,
            len(batch),
            lens.astype("i8").sum(0),
            sum(1 for p in split if p == "valid"),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        batch.clear()

    for s, sty, y, ids, d in rows():
        batch.append((s, sty, y, ids, d))
        total[s] += 1
        if len(batch) == 1024:
            push(batch, shard)
            shard += 1
    if batch:
        push(batch, shard)
        shard += 1
    if not total["train"] or not total["valid"]:
        raise ValueError("empty source partition")
    (work / "index.json").write_text(
        json.dumps({"shards": shard, "counts": total, "digest": digest(REFERENCE)}),
        encoding="utf-8",
    )
    print(total, flush=True)


def records(work, valid=False):
    meta = json.loads((work / "index.json").read_text(encoding="utf-8"))
    if meta["digest"] != digest(REFERENCE):
        raise ValueError("manifest changed")
    for i in range(meta["shards"]):
        with np.load(work / f"z{i:04d}.npz", allow_pickle=False) as z:
            splits = z["valid"]
            lens = z["lens"]
            mel = z["mel"]
            ids = z["ids"]
            dur = z["dur"]
        a = b = 0
        for v, (n, t) in zip(splits, lens.astype("i4")):
            if bool(v) == valid:
                yield (
                    mel[a : a + n].copy(),
                    ids[b : b + t].copy(),
                    dur[b : b + t].copy(),
                )
            a += n
            b += t


def make_batch(rows, *, rng=None, train=False, noise=1.0):
    frames = np.array([len(y) for y, _, _ in rows], "i8")
    n = (frames + 1) // 2
    cnt = np.array([len(ids) for _, ids, _ in rows], "i8")
    size = len(n)
    T = int(n.max())
    L = int(cnt.max())
    labels = np.zeros((size, L), "i8")
    align = np.zeros((size, T), "i8")
    signal = np.zeros((size, T * 2, 50), "f")
    keep = np.arange(T)[None, :] < n[:, None]
    for i, (y, ids, d) in enumerate(rows):
        u = len(y)
        val = (y.astype("f") - 113) / 55.0
        if train:
            bias, gain, slope = rng.normal(size=3).astype("f")
            val *= 1 + noise * 0.08 * gain
            val += noise * (
                0.085 * bias + 0.083 * slope * np.linspace(-1, 1, 50, dtype="f")
            )
            if rng.random() < 0.22:
                lo = int(rng.integers(0, 46))
                val[:, lo : lo + 3] = 0.0
        signal[i, :u] = val
        if u % 2:
            signal[i, u] = val[-1]
        labels[i, : len(ids)] = ids
        align[i, : n[i]] = np.repeat(ids, d)[::2]
    return tuple(map(torch.from_numpy, (signal, labels, n, cnt, align, keep)))


class Unit(nn.Module):
    def __init__(self, h, dilation, drop=0.10):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.local = nn.Conv1d(
            h, h, 5, padding=2 * dilation, groups=h, dilation=dilation
        )
        self.out = nn.Sequential(
            nn.Linear(h, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, h)
        )

    def forward(self, x, mask):
        z = self.norm(x) * mask
        z = self.local(z.transpose(1, 2)).transpose(1, 2)
        return x + self.out(z) * mask


class Ear(nn.Module):
    """Character CTC on 21.33 ms pairs with an auxiliary local alignment head."""

    def __init__(self, h=96, depth=6):
        super().__init__()
        self.inputs = nn.Sequential(nn.Linear(100, h), nn.LayerNorm(h), nn.SiLU())
        self.blocks = nn.ModuleList(
            Unit(h, d) for d in [1, 1, 2, 3, 2, 1, 4, 1][:depth]
        )
        self.norm = nn.LayerNorm(h)
        self.classifier = nn.Linear(h, len(characters))
        self.anchor = nn.Linear(h, len(characters))

    def forward(self, features, mask):
        x = self.inputs(features.reshape(len(features), -1, 100))
        valid = mask[:, :, None].to(x.dtype)
        for layer in self.blocks:
            x = layer(x, valid)
        x = self.norm(x)
        return self.classifier(x), self.anchor(x)


def acoustic(y):
    """Convert an even number of 100-bin raw natural-log frames to ear units."""
    return ((y.reshape(*y.shape[:2], 50, 2).mean(-1) + 11.625) * 15.0 - 113.0) / 55.0


def objective(model, batch, alignment=0.33):
    x, ids, n, cnt, slots, mask = batch
    a, b = model(x, mask)
    ctc = F.ctc_loss(
        F.log_softmax(a, 2).transpose(0, 1), ids, n, cnt, blank=0, zero_infinity=True
    )
    anchor = F.cross_entropy(b.transpose(1, 2), slots, ignore_index=0)
    acc = ((b.argmax(2) == slots) & mask).sum() / mask.sum()
    loss = ctc + alignment * anchor
    return (
        loss,
        torch.stack((loss.detach(), ctc.detach(), anchor.detach(), acc)),
        a.detach().argmax(2),
    )


def decode(seq):
    last = 0
    parts = []
    for j in seq:
        if j and j != last:
            parts.append(characters[j])
        last = j
    return "".join(parts).strip()


def dist(a, b):
    prev = list(range(len(b) + 1))
    for i, c in enumerate(a):
        nxt = [i + 1]
        for j, d in enumerate(b):
            nxt.append(min(prev[j] + (c != d), prev[j + 1] + 1, nxt[-1] + 1))
        prev = nxt
    return prev[-1]


@torch.no_grad()
def evaluate(model, valid, b=24):
    model.eval()
    ctr = Counter()
    stats = []
    for i in range(0, len(valid), b):
        batch = make_batch(valid[i : i + b])
        _, values, prediction = objective(model, batch)
        stats.append(values.numpy())
        for (_, ids, d), s, n in zip(
            valid[i : i + b], prediction.numpy(), batch[2].numpy()
        ):
            hyp = decode(s[: int(n)].tolist())
            ref = "".join(characters[k] for k in ids)
            ctr.update(
                words=len(ref.split()),
                letters=len(ref),
                cer=dist(ref, hyp),
                wer=dist(ref.split(), hyp.split()),
            )

    model.train()
    return {**ctr, "stats": np.mean(stats, axis=0).round(5).tolist()}


def order(data, b, rng):
    rows = np.array([len(y) for y, _, _ in data])
    keys = rows + rng.normal(0, 8, size=len(rows))
    ids = np.argsort(keys)
    pieces = [ids[j * b : (j + 1) * b] for j in range(len(ids) // b)]
    rng.shuffle(pieces)
    return pieces


def train(a):
    if a.batch < 1 or a.epochs < 1 or a.valid < 1 or not 1 <= a.depth <= 8:
        raise ValueError("invalid batch, depth or epoch count")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    start = time.monotonic()
    model = Ear(a.width, a.depth)
    opt = ShiraStep(model.parameters(), lr=a.lr, cap=0.87, weight_decay=0.003)
    data = list(records(a.work, False))
    valid = list(records(a.work, True))
    rng.shuffle(data)
    rng.shuffle(valid)
    if a.limit:
        data = data[: a.limit]
    if len(data) < a.batch or not valid:
        raise ValueError("need at least one batch and one validation utterance")
    valid = sorted(valid[: a.valid], key=lambda r: len(r[0]))
    print(
        "setup",
        len(data),
        len(valid),
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    step = 0
    history = []
    for epoch in range(a.epochs):
        items = order(data, a.batch, rng)
        block = []
        tic = time.monotonic()
        for j, ix in enumerate(items):
            cur = epoch + j / len(items)
            step += 1
            for g in opt.param_groups:
                g["lr"] = (
                    a.lr
                    * min(1, (step + 24) / 240)
                    * (0.19 + 0.81 * math.cos(0.5 * math.pi * cur / a.epochs) ** 2)
                )
            batch = make_batch(
                [data[i] for i in ix], rng=rng, train=True, noise=a.noise
            )
            loss, stats, _ = objective(model, batch, a.anchor)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            block.append(stats.numpy())
            if j in (20, 100, 200) or j % 350 == 349:
                print(
                    epoch,
                    j,
                    np.mean(block[-50:], axis=0).round(3),
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
        ev = evaluate(model, valid, b=a.batch)
        print(
            "dev",
            epoch,
            round(time.monotonic() - start, 1),
            np.mean(block, axis=0).round(4),
            np.array(ev["stats"]).round(4),
            round(ev["cer"] / ev["letters"], 4),
            round(ev["wer"] / ev["words"], 4),
            flush=True,
        )
        torch.save(model.state_dict(), a.work / (a.name + "-latest.pt"))
        if epoch % 3 == 2:
            torch.save(model.state_dict(), a.work / (a.name + f"-{epoch + 1}.pt"))
        history.append(
            {"epoch": epoch, "train": np.mean(block, axis=0).tolist(), "dev": ev}
        )
        summary = {
            **json.loads((a.work / "index.json").read_text(encoding="utf-8")),
            "seed": a.seed,
            "width": a.width,
            "depth": a.depth,
            "parameters": sum(p.numel() for p in model.parameters()),
            "checked": len(valid),
            "batch": a.batch,
            "learning_rate": a.lr,
            "anchor": a.anchor,
            "epochs": history,
        }
        (a.work / (a.name + ".json")).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=WORK)

    for k, v in {
        "name": "reader",
        "epochs": 15,
        "width": 96,
        "depth": 6,
        "batch": 18,
        "noise": 1.0,
        "lr": 0.0038,
        "anchor": 0.31,
        "valid": 384,
        "limit": 0,
        "seed": 617432,
    }.items():
        p.add_argument("--" + k, default=v, type=type(v))
    p.add_argument("--collect", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args.work)
    else:
        train(args)


if __name__ == "__main__":
    main()
