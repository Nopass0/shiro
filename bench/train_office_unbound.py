"""Обучить фильтр неизвестных объектов действия на отдельных русских шаблонах."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from shira.office_request import _words, normal
from shira.office_unbound import (
    N_CLASSES,
    UNKNOWN,
    WINDOW,
    category,
    classes,
    predicate,
    probability,
    windows,
)
from shira.optim import ShiraStep

SEED = 4293801
WIDTH = 16
THRESHOLDS = (0.2, 0.4, 0.55, 0.7, 0.8, 0.9, 0.95, 0.99)
TRAIN = (
    (
        "открой",
        "покажи",
        "проверь",
        "выведи",
        "сравни",
        "напиши",
        "составь",
        "нужен",
        "мне нужно",
    ),
    (
        "досье",
        "визуализацию",
        "сертификат",
        "спецификацию",
        "бюджет",
        "табель",
        "комплект",
        "сметчик",
        "рейтинг",
        "аудиофайл",
        "войс",
        "журналирование",
    ),
    ("сумму", "черновик", "справку", "отчёт", "объём", "заказы", "записку", "выручку"),
    (
        "ткни",
        "зачти",
        "обработай",
        "перечисли",
        "сведи",
        "отобрази",
        "посравнивай",
        "обобщи",
    ),
    (
        "пожалуй",
        "скорее",
        "пожалста",
        "точнее",
        "безошибочно",
        "внимательно",
        "быстренько",
    ),
)
OTHER = (
    (
        "подготовь",
        "прочитай",
        "создай",
        "хочу",
        "сверь",
        "сохрани",
        "покажите",
        "мне нужна",
    ),
    (
        "легенду",
        "рейс",
        "дату",
        "опросник",
        "аватар",
        "объявление",
        "служебку",
        "слайд",
        "квитанцию",
        "счётчик",
    ),
    ("рубли", "заявки", "деньги", "ответ", "литры", "обзор", "сводку"),
    ("выполни", "пересмотри", "итожь", "перепиши", "посчти", "воспроизведи"),
    ("аккуратно", "подробно", "срочно", "побыстрее", "сначалаа", "неспешно"),
)


def sample(rng, other):
    verbs, bad, good, missing, adverbs = OTHER if other else TRAIN
    negative = rng.random() < 0.62
    placed = rng.randrange(1, 5)
    where = rng.randrange(placed)
    phrases = []
    marked = None
    for i in range(placed):
        broken = negative and where == i
        verb = rng.choice(missing if rng.random() < 0.17 else verbs)
        obj = rng.choice(bad if broken else good)
        area = rng.choice(("", "", "", "", "краткую ", "новый ", "общую ", "мне "))
        if rng.random() < 0.23:
            phrase = f"{area}{obj} {verb}"
        else:
            phrase = f"{verb} {area}{obj}"
        if broken:
            marked = obj
        if not broken and rng.random() < 0.19:
            phrase += " и " + rng.choice(good)
        if rng.random() < 0.30:
            phrase = rng.choice(adverbs) + " " + phrase
        if rng.random() < 0.12:
            phrase += " " + rng.choice(adverbs)
        phrases.append(phrase)
    q = "Учебная почта" + rng.choice((" ", ". "))
    for i, v in enumerate(phrases):
        q += (
            rng.choice((" и ", ". ", " а ", ", ", " ", " ", " затем ", " потом "))
            if i
            else ""
        ) + v
    return q, marked


def data(seed, count, other):
    rng = random.Random(seed)
    inp = []
    labels = []
    examples = []
    digest = hashlib.sha256()
    for _ in range(count):
        q, marked = sample(rng, other)
        words = _words(q)
        if marked is not None:
            marked = normal(marked)
        if marked is not None and category(marked) != UNKNOWN:
            raise ValueError(marked)
        y = [int(w == marked) for w in words if category(w) == UNKNOWN]
        x = classes(q)
        if len(y) != x.count(UNKNOWN) or sum(y) != (marked is not None):
            raise ValueError("Неверная разметка", q, marked)
        if y:
            inp.append(windows(x))
            labels.extend(y)
        examples.append((x, marked is not None))
        digest.update(f"{marked or '-'} {q}\n".encode())
    return (
        torch.tensor(np.vstack(inp), dtype=torch.int64),
        torch.tensor(labels, dtype=torch.float32),
        examples,
        digest.hexdigest(),
    )


class Completeness(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(0.08 * torch.randn(2 * WINDOW + 1, N_CLASSES, WIDTH))
        self.hidden = nn.Parameter(torch.zeros(WIDTH))
        self.head = nn.Linear(WIDTH, 1)

    def forward(self, x):
        h = torch.tanh(self.table[torch.arange(x.shape[1]), x].sum(1) + self.hidden)
        return self.head(h).squeeze(-1)

    def export(self):
        return dict(
            zip(
                ("embedding", "bias", "output", "offset"),
                [
                    p.detach().numpy().copy()
                    for p in (
                        self.table,
                        self.hidden,
                        self.head.weight[0],
                        self.head.bias,
                    )
                ],
                strict=True,
            )
        )


def evaluate(scores, flags):
    targets = np.asarray(flags, dtype=bool)
    cut = np.asarray(scores, dtype=bool)
    return {
        "blocked_invalid": int((targets & cut).sum()),
        "missed_invalid": int((targets & ~cut).sum()),
        "blocked_valid": int((~targets & cut).sum()),
        "kept_valid": int((~targets & ~cut).sum()),
    }


def fit(output, summary):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    x, y, examples, sha = data(SEED, 9800, False)
    vx, vy, valid, digest = data(SEED + 1, 1600, False)
    network = Completeness()
    optim = ShiraStep(network.parameters(), lr=0.007)
    best = None
    trace = []
    lengths = [tokens.count(UNKNOWN) for tokens, _ in valid]
    labels = np.asarray([flag for _, flag in valid], bool)
    for epoch in range(1, 13):
        for index in torch.randperm(len(x)).split(128):
            loss = nn.functional.binary_cross_entropy_with_logits(
                network(x[index]), y[index]
            )
            optim.zero_grad()
            loss.backward()
            optim.step()
        with torch.no_grad():
            logits = network(vx).sigmoid().numpy()
            scores = np.zeros(len(valid), np.float32)
            np.maximum.at(scores, np.repeat(np.arange(len(valid)), lengths), logits)
            rank = None
            for threshold in THRESHOLDS:
                info = evaluate(scores >= threshold, labels)
                key = (
                    3 * info["missed_invalid"] + info["blocked_valid"],
                    info["blocked_valid"],
                )
                if rank is None or key < rank:
                    rank = key
                    report = info | {"epoch": epoch, "threshold": threshold}
                if best is None or key < best:
                    best = key
                    state = network.export()
                    chosen = info | {"epoch": epoch, "threshold": threshold}
            trace.append(report)
    with output.open("xb") as f:
        np.savez_compressed(f, **state)
    _, _, held, held_hash = data(SEED + 2, 2400, True)
    stats = {
        "seed": SEED,
        "parameters": sum(t.numel() for t in network.parameters()),
        "weights_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "architecture": "7 positions x 10 shared word classes x 16-dimensional embedding, tanh + logistic. Max over unknown words. Can only abstain.",
        "optimizer": "ShiraStep lr 0.007, 12 epochs, 128 examples. Threshold and epoch chosen on validation by 3 * missed invalid + blocked valid.",
        "train": {
            "sha256": sha,
            "count": len(examples),
            "windows": len(y),
            "positive_windows": int(y.sum()),
        },
        "validation": {
            "sha256": digest,
            "count": len(valid),
            "windows": len(vy),
            "trace": trace,
            "chosen": chosen,
        },
        "held": {"sha256": held_hash, "count": len(held)},
    }
    weights = {k: v.copy() for k, v in np.load(output, allow_pickle=False).items()}
    for name, group in (("validation", valid), ("held", held)):
        flags = [flag for _, flag in group]
        stats[name]["network"] = evaluate(
            [probability(t, weights) >= chosen["threshold"] for t, _ in group], flags
        )
        stats[name]["rule"] = evaluate([not predicate(t) for t, _ in group], flags)
    if stats["validation"]["network"] != {
        k: chosen[k] for k in stats["validation"]["network"]
    }:
        raise ValueError("Сбой экспорта")
    with summary.open("x", encoding="utf8") as f:
        print(json.dumps(stats, ensure_ascii=False, indent=2), file=f)
    print(chosen, stats["held"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    fit(args.output, args.report)
