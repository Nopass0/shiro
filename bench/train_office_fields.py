"""Обучить два классификатора подписи поля. Для рабочего клиента нужен только Rust."""

import argparse
import hashlib
import json
import random
import re
import struct
from pathlib import Path

import torch
from torch import nn

from shira.optim import ShiraStep

D = 8192
KEYS = 35
N = 65
SOURCE = Path("data/office_fields.tsv")
MODEL = Path("models/office-fields.bin")
SEED = 431726
FORMS = {
    "идентификатор": "id",
    "ид": "id",
    "арт": "артикул",
    "no": "номер",
    "кол-во": "количество",
    "факт.": "факт",
}
SPACE = re.compile("[^а-яa-z0-9]+")


def words(text):
    s = (
        text.lower()
        .replace("ё", "е")
        .replace("№", " номер ")
        .replace("#", " номер ")
        .replace("кол-во", "количество")
    )
    return [FORMS.get(w, w) for w in SPACE.split(s) if w]


def bucket(s):
    h = 5381
    for c in s.encode("utf8"):
        h = (33 * h + c) & (D - 1)
    return h


def features(text):
    tags = set()
    for word in words(text):
        if len(word) <= 2:
            tags.add(bucket("=" + word))
            continue
        tags.add(bucket("=" + word))
        padded = "^" + word + "$"
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                tags.add(bucket(padded[i : i + n]))
    return sorted(tags)


def noisy(text, rng):
    a = words(text)
    if rng.random() < 0.5:
        rng.shuffle(a)
    if rng.random() < 0.5:
        for i, v in enumerate(a):
            if len(v) >= 6 and rng.random() < 0.4:
                a[i] = v[: rng.choice([3, 4, -1, -2])]
    if rng.random() < 0.26:
        a.append(
            rng.choice(
                [
                    "показатель",
                    "значение",
                    "данные",
                    "запись",
                    "есть",
                    "итого",
                    "наш",
                    "из",
                    "колонка",
                    "всего",
                    "ведомость",
                ]
            )
        )
    return " ".join(a)


def dataset(seed):
    rows = [s.split("\t") for s in SOURCE.read_text(encoding="utf8").splitlines()]
    if not (
        len(rows) == N
        and all((i < KEYS) == row[0].startswith("k.") for i, row in enumerate(rows))
    ):
        raise ValueError("Нарушен порядок классов.")
    rng = random.Random(seed)
    seen = {}
    partition = {"train": [], "dev": [], "test": []}
    collisions = []
    for k, (name, *titles) in enumerate(rows):
        grouped = {}
        for title in titles:
            key = (k < KEYS, tuple(features(title)))
            if seen.setdefault(key, name) != name:
                collisions.append((title, name, seen[key]))
            grouped.setdefault(key, []).append(title)
        shuffled = list(grouped.values())
        rng.shuffle(shuffled)
        for i, bundle in enumerate(shuffled):
            target = "dev" if i < 2 else "test" if i < 4 else "train"
            partition[target].extend((s, k) for s in bundle)
    if collisions:
        raise ValueError(f"У классов совпали признаки {collisions}")
    reserved = {tuple(features(s)) for p in ["dev", "test"] for s, k in partition[p]}
    train = partition["train"].copy()
    for s, k in partition["train"]:
        for _ in range(6):
            t = noisy(s, rng)
            if tuple(features(t)) not in reserved:
                train.append((t, k))
    return partition, train


def tensor(examples):
    xs = [features(s) for s, _ in examples]
    x = torch.full((len(xs), max(map(len, xs))), D, dtype=torch.long)
    for i, row in enumerate(xs):
        if not row:
            raise ValueError("Пустой заголовок.")
        x[i, : len(row)] = torch.tensor(row, dtype=torch.long)
    return x, torch.tensor([k for _, k in examples])


def logits(weights, x, y):
    # Последний нулевой вектор служит для заполнения переменной длины.
    w = nn.functional.embedding_bag(x, weights, mode="sum", padding_idx=D)
    z = w / (x != D).sum(dim=1, keepdim=True).sqrt()
    return z.masked_fill((y[:, None] < KEYS) != (torch.arange(N) < KEYS), float("-inf"))


def quant(weights):
    scale = weights[:D].abs().max() / 127
    if scale <= 0:
        raise ValueError("Нулевые веса.")
    q = (weights / scale).round().clip(-127, 127)
    return q * scale, struct.pack("<4sHHHHf", b"SOF1", D, N, KEYS, 0, float(scale)) + q[
        :D
    ].numpy().astype("<i1").tobytes()


def report(z, y):
    p = z.softmax(1)
    high, idx = p.max(1)
    correct = idx == y
    result = {"n": y.numel(), "right": int(correct.sum())}
    for floor in (0.4, 0.6, 0.8, 0.9):
        accept = high >= floor
        result[str(floor)] = {
            "right": int((accept & correct).sum()),
            "wrong": int((accept & ~correct).sum()),
        }
    return result


def train(epochs, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    split, augmented = dataset(seed)
    x, y = tensor(augmented)
    tx, ty = tensor(split["train"])
    vx, vy = tensor(split["dev"])
    weights = nn.Parameter(torch.zeros((D + 1, N)))
    optim = ShiraStep([weights], lr=0.024, weight_decay=0.0001)
    history = []
    best = None
    for epoch in range(1, epochs + 1):
        loss_total = 0
        for batch in torch.randperm(len(x)).split(512):
            z = logits(weights, x[batch], y[batch])
            loss = nn.functional.cross_entropy(z, y[batch])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            loss_total += float(loss.item()) * len(batch)
        with torch.no_grad():
            q, _ = quant(weights.detach())
            dev = logits(q, vx, vy)
            score = report(dev, vy)
            train_score = report(logits(q, tx, ty), ty)
            nll = nn.functional.cross_entropy(dev, vy).item()
            criterion = (score["right"], -nll)
            if best is None or criterion > best[0]:
                best = (criterion, epoch, weights.detach().clone())
            if epoch in (1, 3, 6, 10, 15, 20, 25, 30, 40, 50, epochs):
                history.append(
                    {
                        "epoch": epoch,
                        "loss": round(loss_total / len(x), 6),
                        "dev_loss": round(nll, 6),
                        "train": train_score["right"],
                        "dev": score["right"],
                    }
                )
    _, epoch, w = best
    q, blob = quant(w)
    result = {
        "seed": seed,
        "epochs": epochs,
        "epoch": epoch,
        "examples_augmented": len(augmented),
        "train_titles": len(split["train"]),
        "optimizer": "ShiraStep",
        "classes": N,
        "buckets": D,
        "int8_parameters": N * D,
        "bytes": len(blob),
        "data_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256(
            json.dumps(split, sort_keys=True).encode()
        ).hexdigest(),
        "model_sha256": hashlib.sha256(blob).hexdigest(),
        "history": history,
        "sets": {},
    }
    for name, rows in split.items():
        x, y = tensor(rows)
        a, b = logits(w, x, y), logits(q, x, y)
        result["sets"][name] = {
            "fp32": report(a, y),
            "s8": report(b, y),
            "changed": int((a.argmax(1) != b.argmax(1)).sum()),
        }
    return result, blob


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=MODEL)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    stats, blob = train(a.epochs, a.seed)
    a.output.write_bytes(blob)
    a.report.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {k: [v["s8"]["right"], v["s8"]["n"]] for k, v in stats["sets"].items()}
        ),
        stats["model_sha256"],
    )


if __name__ == "__main__":
    main()
