"""Научить различать определения, дополнения и независимые слова пары."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from bench.office_word_order import SEED, UD_HASHES, annotated, synthetic
from shira.optim import ShiraStep

WIDTH = 2048
HIDDEN = 8
MID = 24
OUTPUTS = 5
N = 4
GATE = 0.97
REV = [0, 2, 1, 4, 3]


def bucket(s):
    h = 5381
    for x in s.encode("utf8"):
        h = (h * 33 + x) & (WIDTH - 1)
    return h


def features(s):
    # Только последние 1–3 буквы и диапазон длины.
    return [bucket(s[-i:]) for i in range(1, 4)] + [bucket("#" + str(min(9, len(s))))]


def corpus(directory):
    synthetic_cases = {split: synthetic(split) for split in UD_HASHES}
    seen = {
        tuple(sorted((a, b))) for rows in synthetic_cases.values() for a, b, _ in rows
    }
    ud = {}
    removed = {}
    for split in UD_HASHES:
        raw = (directory / f"ud-{split}.conllu").read_bytes()
        rows = annotated(raw, split)
        keep = [(a, b, k) for a, b, k in rows if tuple(sorted((a, b))) not in seen]
        removed[split] = len(rows) - len(keep)
        ud[split] = keep
        seen.update(tuple(sorted((a, b))) for a, b, _ in keep)
    groups = {}
    for key, source in (("own", synthetic_cases), ("UD", ud)):
        for split, cases in source.items():
            name = f"{key}_{split}"
            groups[name] = (
                torch.tensor(
                    [[features(a), features(b)] for a, b, _ in cases], dtype=torch.int32
                ),
                torch.tensor([c for a, b, c in cases], dtype=torch.int64),
            )
    return groups, removed


class Sort(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab = nn.Embedding(WIDTH, HIDDEN)
        nn.init.normal_(self.vocab.weight, std=0.05)
        self.middle = nn.Linear(HIDDEN * 2, MID)
        self.out = nn.Linear(MID, OUTPUTS)

    def forward(self, x, q=None):
        values = nn.functional.embedding(x, q if q is not None else self.vocab.weight)
        return self.out(self.middle(values.sum(2).flatten(1)).relu())

    def pack(self):
        raw = self.vocab.weight.detach()
        scale = raw.abs().max().clamp_min(1e-8) / 127
        q = (raw / scale).round().clamp(-127, 127).to(torch.int8)
        head = struct.pack(
            "<4sHBBBBHf", b"SOY1", WIDTH, HIDDEN, N, MID, OUTPUTS, 0, scale
        )
        for layer in (self.middle, self.out):
            for t in (layer.bias, layer.weight):
                head += t.detach().numpy().astype("<f4").tobytes()
        return q * scale, head + q.numpy().tobytes()


def classify(model, x, q):
    y = model(x, q).softmax(1)
    z = model(x.flip(1), q).softmax(1)[:, REV]
    confidence, guess = torch.minimum(y, z).max(dim=1)
    return torch.where(confidence >= GATE, guess, 0), y.argmax(1)


def evaluate(model, pair, q):
    x, expected = pair
    answer, raw = classify(model, x, q)
    n = len(expected)
    pos = int((expected != 0).sum())
    right = int(((expected == answer) & (answer != 0)).sum())
    wrong = int(((expected != answer) & (answer != 0)).sum())
    confusion = torch.bincount(expected * OUTPUTS + answer, minlength=OUTPUTS**2).view(
        OUTPUTS, OUTPUTS
    )
    return {
        "rows": n,
        "positive": pos,
        "negative": n - pos,
        "raw_right": int((raw == expected).sum()),
        "selected": right,
        "wrong": wrong,
        "rejected": int(((expected == 0) & (answer == 0)).sum()),
        "precision": round(right / max(1, right + wrong), 6),
        "recall": round(right / max(1, pos), 6),
        "confusion": confusion.tolist(),
    }


def fit(groups, with_ud, epochs, lr):
    torch.manual_seed(SEED)
    model = Sort()
    opt = ShiraStep(model.parameters(), lr=lr, weight_decay=0.001)
    x, y = groups["own_train"]
    if with_ud:
        a, b = groups["UD_train"]
        x = torch.cat([x, a])
        y = torch.cat([y, b])
    best = None
    history = []
    criterion = nn.CrossEntropyLoss()
    # Одинаковое число обновлений в обоих опытах. Полная выборка
    # и повтор случайной её части до фиксированного количества строк.
    count = len(groups["own_train"][0]) + len(groups["UD_train"][0])
    for epoch in range(1, epochs + 1):
        order = torch.cat(
            [torch.randperm(len(x)) for _ in range(math.ceil(count / len(x)))]
        )[:count]
        total = 0
        for idx in order.split(512):
            opt.zero_grad(set_to_none=True)
            objective = criterion(model(x[idx]), y[idx])
            objective.backward()
            opt.step()
            total += float(objective.detach()) * len(idx)
        with torch.inference_mode():
            q, packed = model.pack()
            dev = {
                key: evaluate(model, groups[key + "_dev"], q) for key in ["own", "UD"]
            }
            criterion_dev = sum(
                (v["selected"] - 8 * v["wrong"]) / max(v["positive"], 1)
                for v in dev.values()
            )
            if not best or criterion_dev > best[0]:
                best = (
                    criterion_dev,
                    epoch,
                    {k: v.clone() for k, v in model.state_dict().items()},
                )
            history.append(
                {
                    "epoch": epoch,
                    "loss": round(total / count, 6),
                    "dev": {k: [v["selected"], v["wrong"]] for k, v in dev.items()},
                }
            )
    _, best_epoch, weights = best
    model.load_state_dict(weights)
    with torch.inference_mode():
        quant, packed = model.pack()
        result = {
            "sha256": hashlib.sha256(packed).hexdigest(),
            "bytes": len(packed),
            "ud": with_ud,
            "epoch": best_epoch,
            "epochs": epochs,
            "steps_per_epoch": math.ceil(count / 512),
            "lr": lr,
            "gate": GATE,
            "train_rows": len(y),
            "train_labels": dict(sorted(Counter(y.tolist()).items())),
            "history": history,
            "measures": {
                key: evaluate(model, v, quant)
                for key, v in groups.items()
                if not key.endswith("train")
            },
            "quantization_changes": {
                key: int(
                    (
                        classify(model, v[0], quant)[0]
                        != classify(model, v[0], None)[0]
                    ).sum()
                )
                for key, v in groups.items()
                if key.endswith("test")
            },
        }
    return packed, result


def train(directory, dest, epochs=32, lr=0.014):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    groups, removed = corpus(directory)
    result = {
        "torch": torch.__version__,
        "seed": SEED,
        "optimizer": "ShiraStep",
        "UD_source": UD_HASHES,
        "ud_removed": removed,
        "synthetic_source": hashlib.sha256(
            Path("bench/office_word_order.py").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest(),
    }
    dest.mkdir(exist_ok=False)
    for with_ud, label in [(False, "control"), (True, "joint")]:
        model, r = fit(groups, with_ud, epochs, lr)
        with (dest / f"{label}.bin").open("xb") as f:
            f.write(model)
        print(label, r["epoch"], r["sha256"], flush=True)
        for k, d in r["measures"].items():
            print(k, d["positive"], d["selected"], d["wrong"], flush=True)
        result[label] = r
    (dest / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    train(args.directory, args.dest)
