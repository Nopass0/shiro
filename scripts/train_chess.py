"""Distill a local depth-three search into a 16-unit integer quiet-move ranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

FEATURES, FACTORS, WIDTH = 1302, 12, 16
SCALE = 32
EMPTY = -32000


def load(path: Path):
    raw = path.read_bytes()
    magic, categories, indices, games = struct.unpack_from("<4sIII", raw)
    if (magic, categories, indices) != (
        b"SCP1",
        FEATURES,
        FACTORS,
    ) or not 10 <= games <= 1000:
        raise ValueError("unrecognized training corpus")
    groups = []
    pos = 16
    while pos < len(raw):
        game, n = struct.unpack_from("<IB", raw, pos)
        pos += 5
        if game >= games or not 5 <= n <= 218:
            raise ValueError("invalid position group")
        samples = np.frombuffer(
            raw, dtype="<i2", count=n * (FACTORS + 1), offset=pos
        ).reshape(n, -1)
        groups.append((game, samples))
        pos += samples.nbytes
    if not groups or groups[-1][0] != games - 1:
        raise ValueError("incomplete training corpus")
    size = max(len(s) for _, s in groups)
    data = torch.zeros(len(groups), size, FACTORS, dtype=torch.int16)
    scores = torch.full((len(groups), size), EMPTY, dtype=torch.float32)
    ids = torch.empty(len(groups), dtype=torch.int32)
    for index, (game, rows) in enumerate(groups):
        ids[index] = game
        values = torch.from_numpy(rows.copy())
        scores[index, : len(rows)] = values[:, 0]
        data[index, : len(rows)] = values[:, 1:]
    if data.min() < 0 or data.max() >= FEATURES:
        raise ValueError("bad feature id")
    a, b = games * 8 // 10, games * 9 // 10
    splits = [
        torch.argwhere(mask).flatten()
        for mask in (ids < a, (ids >= a) & (ids < b), ids >= b)
    ]
    return (
        data,
        scores,
        splits,
        {
            "games": games,
            "split_games": [a, b - a, games - b],
            "positions": len(groups),
            "split_positions": [len(s) for s in splits],
            "quiet_moves": int((scores != EMPTY).sum()),
            "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        },
    )


class Ranker(nn.Module):
    # The positive and negative halves implement a signed linear readout with
    # fixed weights. ReLU homogeneity absorbs their magnitudes into each row.
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(FEATURES, WIDTH)
        nn.init.normal_(self.embed.weight, std=0.022)

    def forward(self, ids):
        h = self.embed(ids).sum(2).relu()
        return h[:, :, : WIDTH // 2].sum(2) - h[:, :, WIDTH // 2 :].sum(2)

    @torch.no_grad()
    def quantized(self):
        return (self.embed.weight * SCALE).round().clip(-127, 127).to(torch.int8)


@torch.inference_mode()
def evaluate(net, x, y, ids):
    scores = y[ids]
    valid = scores != EMPTY
    logits = torch.cat([net(x[j].long()) for j in ids.split(128)]).masked_fill(
        ~valid, -torch.inf
    )
    predicted = logits.argmax(1, keepdim=True)
    best = scores.amax(1, keepdim=True)
    chosen = scores.gather(1, predicted)
    rank3 = scores.gather(1, logits.topk(3).indices).amax(1, keepdim=True)

    def mean(v):
        return round(float(v.float().mean()), 6)

    return {
        "positions": len(ids),
        "quiet_moves": int(valid.sum()),
        "first_legal_top1": mean(scores[:, 0:1] == best),
        "random_top1_expected": mean((scores == best).sum(1) / valid.sum(1)),
        "policy_top1": mean(chosen == best),
        "policy_top3": mean(rank3 == best),
        "policy_within_25_cp": mean(chosen >= best - 25),
        "first_legal_regret_cp_clipped": mean((best - scores[:, 0:1]).clamp_max(500)),
        "policy_regret_cp_clipped": mean((best - chosen).clamp_max(500)),
    }


def train(path, seed, epochs):
    if not 1 <= epochs <= 200:
        raise ValueError("epochs")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = time.monotonic()
    x, y, (train, validation, test), report = load(path)
    net = Ranker()
    optim = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.012)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs, eta_min=0.001)
    history = []
    target = (y / 25).masked_fill(y == EMPTY, -torch.inf).softmax(1)
    best_cost = float("inf")
    selected = None
    selected_epoch = 0
    for e in range(1, epochs + 1):
        net.train()
        for idx in train[torch.randperm(len(train))].split(128):
            out = net(x[idx].long()).masked_fill(y[idx] == EMPTY, -1e5)
            loss = -(target[idx] * out.log_softmax(1)).sum(1).mean()
            # Origin/destination tables are the sparsest features. Penalize
            # fitting individual squares more strongly than shared motifs.
            loss = loss + 0.00042 * net.embed.weight[:768].square().sum()
            loss = loss + 0.00012 * net.embed.weight[768:].square().sum()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        sched.step()
        net.eval()
        quant = Ranker().eval()
        quant.embed.weight.data.copy_(net.quantized().float() / SCALE)
        metrics = evaluate(quant, x, y, validation)
        if e == 1 or e % 5 == 0 or e == epochs:
            history.append({"epoch": e, **metrics})
            print(json.dumps(history[-1]), flush=True)
        if metrics["policy_regret_cp_clipped"] < best_cost:
            best_cost = metrics["policy_regret_cp_clipped"]
            selected = net.quantized()
            selected_epoch = e
    net.embed.weight.data.copy_(selected.float() / SCALE)
    held = evaluate(net, x, y, test)
    valid = evaluate(net, x, y, validation)
    if (
        held["policy_top1"] <= held["first_legal_top1"]
        or not torch.isfinite(net.embed.weight).all()
    ):
        raise ValueError("policy failed held-out check")
    out = Path("models/chess_policy.bin")
    out.parent.mkdir(exist_ok=True)
    blob = selected.numpy().tobytes()
    assert len(blob) == FEATURES * WIDTH
    check_rows = x[test[:32]].numpy()
    h = (
        np.frombuffer(blob, np.int8)
        .reshape(FEATURES, WIDTH)[check_rows]
        .astype(np.int32)
        .sum(2)
        .clip(min=0)
    )
    logits = h[:, :, : WIDTH // 2].sum(2) - h[:, :, WIDTH // 2 :].sum(2)
    np.testing.assert_array_equal(
        logits, SCALE * net(x[test[:32]].long()).detach().numpy()
    )
    pending = out.with_suffix(".tmp")
    pending.write_bytes(blob)
    pending.replace(out)
    report.update(
        seed=seed,
        epochs=epochs,
        selected_epoch=selected_epoch,
        threads=1,
        teacher_depth=3,
        label_source="depth 3 plus captures, local search",
        width=WIDTH,
        factors=FACTORS,
        features=FEATURES,
        weight_scale=SCALE,
        bytes=len(blob),
        weights_sha256=hashlib.sha256(blob).hexdigest(),
        seconds=round(time.monotonic() - start, 2),
        history=history,
        validation=valid,
        test=held,
    )
    dest = Path("reports/chess_policy_train.json")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--seed", type=int, default=5384)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train(args.corpus, args.seed, args.epochs)
