"""Обучение двух небольших голов для выбора строк в форме без координат."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from integrations.office.choices import clauses, context, pair, predict
from shira.optim import ShiraStep

TRAIN = (
    "ворота ворота ворота",
    "глубина глубину глубины",
    "модель модель модели",
    "краска краску краски",
    "цена цену цены",
    "дата дату даты",
    "обед обед обеда",
    "запас запас запасов",
    "бортик бортик бортика",
    "строка строку строки",
    "звонки звонки звонков",
    "тариф тариф тарифа",
    "автор автор автора",
    "проект проект проекта",
    "проверка проверку проверки",
    "расходник расходник расходника",
    "сезон сезон сезона",
    "выпуск выпуск выпуска",
    "план план плана",
    "весна весну весны",
    "транспорт транспорт транспорта",
    "курьер курьера курьеры",
    "страница страницу страницы",
    "остаток остаток остаток",
    "область область области",
    "возраст возраст возраста",
    "рейтинг рейтинг рейтинга",
    "клиент клиента клиентов",
    "доставка доставку доставки",
    "срок срок срока",
    "место место места",
    "прибыль прибыль прибыли",
    "семя семя семя",
    "рынок рынок рынок",
    "единица единицу единицы",
    "команда команду команды",
    "фирма фирму фирмы",
    "группа группу группы",
    "отдел отдел отдела",
    "высота высоту высоты",
    "частота частоту частоты",
)
DEV = (
    "часы часы часов",
    "фильм фильм фильма",
    "регион регион региона",
    "цвет цвет цвета",
    "деталь деталь детали",
    "задача задачу задачи",
    "проценты проценты процентов",
    "реклама рекламу рекламы",
    "температура температуру температуры",
)
# Негативные пары с похожим написанием. Остальные отрицательные пары
# генерируются заменой внутри корня и перестановкой слов.
HARD = (
    ("мак", "лак"),
    ("цена", "пена"),
    ("бок", "бот"),
    ("сборка", "уборка"),
    ("план", "планы факт"),
    ("мяч", "меч"),
    ("восход", "исход"),
    ("пробег", "пробел"),
    ("возраст", "возврат"),
    ("рост", "мост"),
    ("число", "численный"),
)
TEMPLATES = (
    "a",
    "P a",
    "P a J b",
    "P a, b J c",
    "P a J b без x",
    "P a кроме x",
    "P a, но E x",
    "P a, а x не N",
    "P a, не N x",
    "P a, а x E",
    "P a и b, а не x",
    "P a, но не N x и y",
    "P a J b, E x",
    "P a, x не N",
    "P a, x E",
    "E x, P a",
    "E x, P a J b",
    "без x P a J b",
    "без x и y P a",
    "x не N, P a",
    "x не N, P a и b",
    "x E, P a",
    "не N x, P a",
    "не N x и y, P a",
    "не N x",
    "P a и b кроме x и y",
    "P a, b, c без x",
    "P a, не x",
    "не x, а a",
    "P a, без x, P b",
    "P a. E x",
    "E x. P a",
    "P a J b. E x J y",
    "P a, E x J y",
    "P a, b и c, но не x",
    "P a J b J c",
    "P a и b, x не N",
    "a P",
    "a P, x не N",
    "a P и b P",
    "a и b P, но x не N",
    "не N x, а a P",
    "не N x, только a",
    "x не N, a P",
    "x не N, a и b P",
    "x не N. a P",
    "не N x, а a и b P",
    "не N x и y. a P",
    "x E. a P",
    "x E. Только a",
    "не N x и y",
    "x и y не N",
    "P a, без x и y",
    "без x и y, только a",
    "мне a, x E",
    "не N x. a и b P",
    "P a, но x и y не N",
    "P a. x и y E",
    "P a, не N x, b P",
    "P a. Только b, E x",
    "сначала E x, потом P a",
    "сначала P a, потом b",
    "a и b, x не N",
    "a и b, x E",
    "a и b, не N x",
    "a и b, но E x",
    "a и b, c P",
    "a, b и c P",
    "a, b и c без x",
    "a J b",
    "a J b, x не N",
    "a, b и c, x E",
    "a, b и c, x не N",
    "a и b. E x",
    "a и b P. E x",
    "a и b P. E x и y",
    "a и b P. x E",
)
DEV_TEMPLATES = (
    "мне нужны a J b",
    "P a и b, но E x и y",
    "без x P a и b",
    "E x, а P a",
    "P a, но не x",
    "не N x. P a и b",
    "x не N, а P a",
    "P a J b, но не N x",
    "P a и b. x E",
    "P a, x не N, P b",
    "a P, а x не N",
    "x не N. Но a и b P",
    "P a. x и y не N",
    "не N x, а a P и b P",
    "a и b P. x не N",
    "без x и y, пожалуйста P a",
)


def role_data(seed, n, test, feature=None):
    rng = random.Random(seed)
    features = []
    labels = []
    for _ in range(n):
        format_str = rng.choice(DEV_TEMPLATES if test else TEMPLATES)
        defaults = {
            "P": rng.choice(
                [
                    "выбери",
                    "посчитай",
                    "включи",
                    "пересчитай",
                    "проверь",
                    "выдели",
                    "отметь",
                    "дай",
                ]
            ),
            "E": rng.choice(["пропусти", "исключи", "игнорируй", "убери"]),
            "N": rng.choice(["считай", "трогай", "включай", "бери", "выбирай"]),
            "J": rng.choice(["и", "плюс", ","]),
        }
        for name, value in defaults.items():
            format_str = format_str.replace(name, value)
        format_str = rng.choice(["", "пожалуйста ", "мне ", "давай "]) + format_str
        seq, codes, groups = clauses(format_str)
        for g in groups:
            assert len(g) == 1 and seq[g[0]] in {"a", "b", "c", "x", "y"}, format_str
            labels.append(seq[g[0]] in {"a", "b", "c"})
            features.append(
                context(codes, g) if feature is None else feature(seq, codes, g)
            )
    return np.stack(features), np.asarray(labels, "f")


def pair_data(seed, n, test):
    rng = random.Random(seed)
    words = [v.split() for v in (DEV if test else TRAIN)]
    features = []
    labels = []
    for _ in range(n):
        row, other = rng.sample(words, 2)
        a, b = rng.choice(row), rng.choice(row)
        if rng.random() < 0.4:
            a, b = (a + " " + other[0], b + " " + other[0])
        if rng.random() < 0.1:
            b = b.replace("а", "a").replace("е", "e").replace("о", "o")
        if rng.random() < 0.4:
            a = a + " " + str(rng.randint(0, 5))
            b = b + " " + a.split()[-1]
        features.append(pair(a, b))
        labels.append(True)
        r = rng.random()
        if r < 0.075:
            core, other_end = a.split()[0], b.split()[0]
            left = rng.randrange(8)
            right = (left + rng.randint(1, 9)) % 10
            a, b = f"{core} {left}", f"{other_end} {right}"
        elif r < 0.2 and not test:
            a, b = rng.choice(HARD)
        elif r < 0.45:
            b = rng.choice(other)
        elif r < 0.60:
            b = b + " " + rng.choice(other)
        elif r < 0.7:
            b = b + " " + str(rng.randint(6, 9))
        else:
            j = rng.randint(0, max(1, len(b.split()[0]) - 3))
            replace = rng.choice([v for v in "зщдвсчжюлф" if v != b[j]])
            if replace == b[j]:
                continue
            b = b[:j] + replace + b[j + 1 :]
        features.append(pair(a, b))
        labels.append(False)
    return np.asarray(features, "f"), np.asarray(labels, "f")


def fit(train, dev, epochs, tag):
    x, y = map(torch.from_numpy, train)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 1))
    optim = ShiraStep(net.parameters(), lr=0.005)
    rows = []
    for i in range(epochs):
        for ids in torch.randperm(len(x)).split(128):
            pred = net(x[ids]).ravel()
            loss = nn.functional.binary_cross_entropy_with_logits(pred, y[ids])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        d = {}
        for j, m in enumerate(net[::2]):
            d[f"{tag}{j}w"] = m.weight.detach().numpy().T.copy()
            d[f"{tag}{j}b"] = m.bias.detach().numpy().copy()
        with torch.no_grad():
            p = predict(d, tag, dev[0])
            rows.append(
                {
                    "epoch": i + 1,
                    "correct": int(((p >= 0.5) == dev[1]).sum()),
                    "confident": int(((p > 0.93) | (p < 0.07)).sum()),
                    "n": len(p),
                    "fp": int(((p > 0.93) & (dev[1] == 0)).sum()),
                }
            )
    return d, {
        "train": len(x),
        "progress": rows,
        "parameters": sum(a.size for a in d.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=472093)
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    start = time.perf_counter()
    result = {"seed": a.seed, "epochs": a.epochs, "optimizer": "ShiraStep", "lr": 0.005}
    weights = {}
    for tag, fn in [("role", role_data), ("pair", pair_data)]:
        torch.manual_seed(a.seed + int(tag == "pair"))
        data, metrics = fit(
            fn(a.seed, 6400, False), fn(a.seed + 1, 700, True), a.epochs, tag
        )
        print(tag, metrics["progress"][-1], flush=True)
        weights.update(data)
        result[tag] = metrics
    np.savez_compressed(a.out, **weights)
    result["sha256"] = hashlib.sha256(a.out.read_bytes()).hexdigest()
    result["seconds"] = round(time.perf_counter() - start, 3)
    result["torch"] = torch.__version__
    a.report.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
