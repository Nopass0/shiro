"""Обучить ранжирование кандидатных словоформ на словаре OpenCorpora.

Для новых слов используется пара окончаний и последняя часть общего начала.
Ни один файл пользовательской таблицы или контрольной команды не требуется.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.optim import ShiraStep

DATA_SHA = "1be09ff680c1a6a058c1839a4406b42af781c9e107aba05f7f4a55437b802d62"
SEED = 203401
WIDTH = 16384
HIDDEN = 12
N = 12
FLOOR = 3
MAX_TAIL = 7
GAP = 7
MAX_HASH = WIDTH - 1


@lru_cache(maxsize=65536)
def h(s):
    n = 5381
    for c in s.encode("utf8"):
        n = (33 * n + c) & MAX_HASH
    return n


def parts(left, right):
    n = min(len(left), len(right))
    i = 0
    while i < n and left[i] == right[i]:
        i += 1
    a, b = sorted((left[i:], right[i:]))
    if i < FLOOR or (not a and not b) or max(len(a), len(b)) > MAX_TAIL:
        return None
    return left[max(i - 2, 0) : i], a, b


def features(piece):
    last, a, b = piece
    # 12 активных признаков, порядок слов не влияет на оценку.
    shift = a + ":" + b
    return [
        h("=" + shift),
        h("^" + last[-1] + shift),
        h("^" + last + shift),
        h("L" + a),
        h("R" + b),
        h("l" + last[-1] + a),
        h("r" + last[-1] + b),
        h(f"#{len(a)}:{len(b)}"),
        h("A" + a[-2:]),
        h("B" + b[-2:]),
        h("T" + a[-2:] + "|" + b[-2:]),
        h("D" + a[:2] + "|" + b[:2]),
    ]


def positive(rng, row):
    pos, stem, ends = row
    for _ in range(20):
        if pos == "INFN" and rng.random() < 0.6:
            choices = [
                e for e in ends if e.endswith(("ли", "но", "на", "ны", "то", "ен"))
            ]
        else:
            choices = ends[:3] if rng.random() < 0.55 else ends
        a = rng.choice(choices or ends)
        b = rng.choice(ends)
        piece = parts(stem + a, stem + b)
        if piece:
            return piece
    return None


def split_data(table, seed, epochs=3, pieces=None):
    # Разбиение до модификаций. Различные основы в обучении и проверке.
    rng = random.Random(seed)
    rows = list(table)
    groups = defaultdict(list)
    negs = []
    confirmed = set()
    for pos, stem, ends in rows:
        groups[stem[:3]].append((stem, ends))
        for _ in range(epochs):
            p = positive(rng, (pos, stem, ends))
            if p:
                confirmed.add(p)
    samples = []
    for row in rows:
        pos, stem, ends = row
        near = groups[stem[:3]]
        for _ in range(epochs):
            p = positive(rng, row)
            if p:
                samples.append((p, 1, "same"))
            # Разная основа при общем начале, в т.ч. родственные слова.
            wrong = None
            if len(near) > 1 and rng.random() < 0.58:
                for _ in range(8):
                    other, b = rng.choice(near)
                    if stem == other:
                        continue
                    wrong = parts(stem + rng.choice(ends), other + rng.choice(b))
                    if wrong and wrong not in confirmed:
                        break
            label = "other"
            if not wrong or wrong in confirmed:
                # Неподходящая парадигма для того же начала.
                for _ in range(14):
                    other = rng.choice(rng.choice(rows)[2])
                    if other in ends:
                        continue
                    wrong = parts(stem + rng.choice(ends), stem + other)
                    if wrong and wrong not in confirmed:
                        break
                label = "mismatch"
            if wrong and wrong not in confirmed:
                negs.append((wrong, 0, label))
    valid = {s[0] for s in samples}
    samples.extend(n for n in negs if n[0] not in valid)
    rng.shuffle(samples)
    if pieces is not None:
        pieces.extend(s[0] for s in samples)
    xs = np.asarray([features(s[0]) for s in samples], dtype=np.int32)
    ys = np.asarray([s[1] for s in samples], dtype=np.float32)
    labels = np.asarray(
        [{"other": 1, "mismatch": 2}.get(s[2], 0) for s in samples], dtype=np.int32
    )
    return torch.from_numpy(xs), torch.from_numpy(ys), torch.from_numpy(labels)


def targeted(train, table, seed, agreement=False):
    # В деловой просьбе глагол «возместили» и в заголовке причастие
    # «возмещено» часто заменяют друг друга. Из всего словаря дополнительно
    # показываем такие формы, а также смену числа и падежа имён.
    rng = random.Random(seed)
    extra = []
    for pos, stem, ends in table:
        if pos == "INFN":
            short = [
                e
                for e in ends
                if e.endswith(("ено", "ано", "ино", "нуто", "то", "но", "яно"))
            ]
            target = [
                e
                for e in ends
                if e.endswith(("ли", "ла", "или", "ыми", "ими", "ым", "ой", "ых", "их"))
            ]
            if not short or not target:
                continue
            base = rng.choice(short)
            options = rng.sample(target, min(len(target), 5))
        elif pos == "ADJF":
            base = ends[0]
            options = rng.sample(ends, min(len(ends), 2))
        else:
            base = ends[0]
            options = rng.sample(ends, min(len(ends), 4))
        if agreement:
            # В таблицах обычны число и дополнение в родительном падеже
            # («принято коробок»), в речи причастие и согласованное с ним
            # дополнение («принятые коробки»). Расширяем только обучение.
            options = options + [
                e for e in ends if e.endswith(("ые", "ие", "ыми", "ими", "енные"))
            ]
            if pos == "NOUN":
                origins = [
                    e for e in ends if e in ("", "ов", "ев", "ей", "ий", "а", "ы", "и")
                ]
                for a in origins:
                    for b in ends:
                        if b not in ("ы", "и", "а", "я", "ами", "ями", "е", "у", "ю"):
                            continue
                        if piece := parts(stem + a, stem + b):
                            extra.append(features(piece))
        for end in options:
            piece = parts(stem + base, stem + end)
            if piece:
                extra.append(features(piece))
    a, b, c = train
    if agreement:
        # Если у одной пары окончаний есть допустимый разбор, не учим
        # отвергать её же из-за автоматически подмешанной словоформы.
        positive_ids = {tuple(e) for e in extra}
        keep = np.array(
            [
                label == 1 or tuple(x.tolist()) not in positive_ids
                for x, label in zip(a.numpy(), b.numpy(), strict=True)
            ]
        )
        a, b, c = (t[keep] for t in train)
    return (
        torch.cat([a, torch.tensor(extra, dtype=a.dtype)]),
        torch.cat([b, torch.ones(len(extra))]),
        torch.cat([c, torch.zeros(len(extra), dtype=c.dtype)]),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(WIDTH, HIDDEN).normal_(0, 0.02))
        self.bias = nn.Parameter(torch.zeros(HIDDEN))
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x, w=None):
        pooled = nn.functional.embedding_bag(
            x, self.weight if w is None else w, mode="sum"
        )
        return self.head((pooled + self.bias).relu()).view(-1)

    def quantize(self):
        raw = self.weight.detach()
        scale = raw.abs().max().clamp_min(1e-8) / 127
        quant = (raw / scale).round().clamp(-127, 127).to(torch.int8)
        packed = struct.pack("<4sIHHf", b"SOI1", WIDTH, HIDDEN, N, scale.item())
        for x in (self.bias, self.head.weight, self.head.bias):
            packed += x.detach().numpy().astype("<f4").tobytes()
        return quant * scale, packed + quant.numpy().tobytes()


def loss(y, gold):
    return nn.functional.binary_cross_entropy_with_logits(y, gold)


def metrics(out, split, threshold):
    _, gold, labels = split
    correct = (out >= threshold) & (gold == 1)
    wrong = (out >= threshold) & (gold == 0)

    def count(x):
        return int(x.sum())

    return {
        "examples": len(out),
        "loss": round(loss(out, gold).item(), 6),
        "pos": count(gold == 1),
        "neg": count(gold == 0),
        "right": count(correct),
        "false": count(wrong),
        "neg_real": count(labels == 1),
        "false_real": count(wrong & (labels == 1)),
        "neg_mismatch": count(labels == 2),
        "false_mismatch": count(wrong & (labels == 2)),
    }


def fit(model, train, dev, epochs, lr):
    history = []
    best = None
    optimizer = ShiraStep(model.parameters(), lr=lr, weight_decay=0.001)
    x, y, _ = train
    for epoch in range(1, epochs + 1):
        total = 0
        for idx in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(model(x[idx]), y[idx])
            objective.backward()
            optimizer.step()
            total += objective.item() * len(idx)
        with torch.no_grad():
            weights, _ = model.quantize()
            pred = model(dev[0], weights)
            report = metrics(pred, dev, GAP)
            key = (
                -report["false_real"],
                report["right"] - 5 * report["false_mismatch"],
                -report["loss"],
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    epoch,
                    {k: v.clone() for k, v in model.state_dict().items()},
                )
            state = {"epoch": epoch, "loss": round(total / len(x), 6), "dev": report}
            history.append(state)
            if epoch in {1, 2, 4, 8, 12, 16, 24, epochs}:
                print(state, flush=True)
    _, index, weights = best
    model.load_state_dict(weights)
    return index, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lr", type=float, default=0.012)
    parser.add_argument("--targeted", action="store_true")
    parser.add_argument("--agreement", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA:
        raise ValueError("Не совпадает подпись словаря")
    table = json.loads(raw)
    if len({v[1] for v in table}) != len(table):
        raise ValueError("Одинаковая основа в разных разделах")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    splits = {
        name: split_data(table[start:end], SEED + start)
        for name, start, end in [
            ("train", 0, 30720),
            ("dev", 30720, 34560),
            ("test", 34560, 38400),
        ]
    }
    if args.agreement and not args.targeted:
        parser.error("--agreement требует --targeted")
    if args.targeted:
        splits["train"] = targeted(splits["train"], table[:30720], SEED, args.agreement)
    model = Net()
    epoch, history = fit(model, splits["train"], splits["dev"], args.epochs, args.lr)
    quant, blob = model.quantize()
    meta = {
        "torch": torch.__version__,
        "seed": SEED,
        "source_sha256": DATA_SHA,
        "optimizer": "ShiraStep",
        "lr": args.lr,
        "epochs": args.epochs,
        "targeted_train": args.targeted,
        "epoch": epoch,
        "history": history,
        "bytes": len(blob),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "gate": GAP,
        "stems": {"train": 30720, "dev": 3840, "test": 3840},
        "splits": {},
    }
    if args.agreement:
        meta["agreement"] = True
    with torch.inference_mode():
        for key, s in splits.items():
            a, b = model(s[0]), model(s[0], quant)
            result = {
                "float": metrics(a, s, GAP),
                "q8": metrics(b, s, GAP),
                "changed": int(((a >= GAP) != (b >= GAP)).sum()),
            }
            meta["splits"][key] = result
            print(key, result, flush=True)
    with args.output.open("xb") as f:
        f.write(blob)
    with args.report.open("x", encoding="utf8") as f:
        print(json.dumps(meta, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main()
