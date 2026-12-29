"""Обучить два малых классификатора пар полей и оценить их на закрытых наборах."""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from integrations.office.matching import (
    NFEATURES,
    VERSION,
    WIDTH,
    candidates,
    profile,
    score,
    suggest,
)
from integrations.office.reconcile import IDENTIFIER, MEASURE, Export
from shira.optim import ShiraStep

TRAIN = (
    (
        "Код",
        "Артикул",
        "Номер",
        "ID",
        "Ключ",
        "Счёт",
        "Заказ",
        "Квитанция",
        "Обозначение",
        "Позиция",
        "Референс",
        "Связь",
    ),
    (
        "Сумма",
        "Стоимость",
        "Выручка",
        "Оплата",
        "Итог",
        "Объём",
        "Количество",
        "Перечислено",
        "Начислено",
        "Отражено",
        "Проведено",
        "Начисления",
    ),
    (
        "Отдел",
        "Год",
        "Участок",
        "Менеджер",
        "Филиал",
        "Склад",
        "Тип",
        "Категория",
        "Изменение",
    ),
)
DEV = (
    (
        "Номер операции",
        "Накладная",
        "Код позиции",
        "Документ",
        "Карточка",
        "Номенклатура",
        "Основание",
        "Операция",
    ),
    (
        "Цена",
        "Общий итог",
        "Платёж",
        "Сумма по акту",
        "К выдаче",
        "Реализация",
        "Поступления",
        "Покрытие",
    ),
    ("Цех", "Магазин", "Доставка", "Смена", "Проект", "Комиссия", "Сотрудник"),
)
HOLDOUT = (
    (
        "SKU",
        "Код отгрузки",
        "Номер сборки",
        "Идентификатор",
        "Заявка",
        "Транзакция",
        "Зафиксировано",
        "Шифр",
        "Объект",
        "Регистрация",
    ),
    (
        "Total",
        "Остаток",
        "Объём поставки",
        "Сумма за смену",
        "Списано",
        "Погашено",
        "Переведено",
        "Оборот",
        "Запас",
        "Обязательства",
    ),
    ("Округ", "Зона", "Серия", "Партия", "Программа", "Агент", "Тариф", "Канал"),
)
KINDS = (
    "ordinary",
    "permuted",
    "changed",
    "legacy",
    "unlabelled",
    "opaque",
    "partial",
    "integer",
    "same_totals",
    "dual_value",
    "dual_key",
    "independent",
    "mixed",
    "tiny",
    "dates",
    "colliding",
)


def code(style, n):
    return (
        f"Z-{n:05d}",
        f"{n:07d}",
        f"ПЛ.{n}-В",
        str(930000 + n),
        f"Р/{n}Н",
        f"{n:04d}/Т",
    )[style]


def example(rng, vocabulary, kind):
    names, labels, decoys = vocabulary
    held = vocabulary is HOLDOUT
    n = 2 if kind == "tiny" else rng.randint(10, 32 if not held else 61)
    identity = rng.sample(range(102, 9000), n * 2)
    style = rng.randint(4, 5) if held else rng.randint(0, 3)
    if kind in ("integer", "colliding"):
        style = 3
    if kind == "legacy":
        style = 1
    keys = [code(style, i) for i in identity]
    money = kind not in {"integer", "legacy", "unlabelled"}
    unit = rng.choice(["₽", "€", "$"]) if money else rng.choice(["шт", "кг", "л", "ч"])
    raw = [
        rng.randint(-1500, 18000) if money else rng.randint(1, 600)
        for _ in range(2 * n)
    ]
    actual = raw[:n].copy()
    changed = rng.sample(range(n), max(1, n // (2 if kind == "changed" else 7)))
    for i in changed:
        actual[i] += rng.choice([-43, -12, 11, 300])
    if kind == "same_totals":
        actual = raw[:n].copy()
        actual[2] += 225
        actual[9] -= 225
    terms = [rng.choice(names), rng.choice(names)]
    amounts = [rng.choice(labels), rng.choice(labels)]
    if kind in {"unlabelled", "opaque", "dual_value", "dual_key"}:
        terms = [x for x in names if not IDENTIFIER.search(x)]
        terms = rng.choices(terms, k=2)
        amounts = rng.choices([x for x in labels if not MEASURE.search(x)], k=2)
    if kind == "ordinary":
        terms[1] = terms[0]
        amounts[1] = amounts[0]
    t1, t2 = [], []
    answer = []
    serial = rng.choice(["№ п/п", "Порядок", "Строка", "N"])
    for side in (0, 1):
        rows = list(range(n))
        rng.shuffle(rows)
        if side and kind == "independent":
            rows = [i + n for i in rows]
        if side and kind in ("partial", "permuted", "dates"):
            q = n // 4
            rows[-q:] = list(range(n, n + q))
        if kind == "legacy":
            rows[-1] = rows[0]
        if kind == "colliding":
            rows[-1] = rows[-2]
        other = (
            unit
            if kind != "mixed" or not side
            else ("€" if unit != "" and unit != "€" else "₽")
        )
        title = amounts[side] + (
            f", {other}"
            if kind not in ("opaque", "dual_value", "unlabelled")
            and rng.random() < 0.84
            or kind == "mixed"
            else ""
        )
        item = []

        def val(i, side=side, n=n):
            x = actual[i] if side and i < n else raw[i]
            if money:
                integer, fraction = divmod(abs(x), 100)
                return (
                    ("-" if x < 0 else "")
                    + str(integer)
                    + ("," if not side else ".")
                    + f"{fraction:02}"
                )
            return str(x)

        item.append(("key", terms[side], [keys[i] for i in rows]))
        item.append(("value", title, [val(i) for i in rows]))
        if kind == "dual_value":
            item.append(
                ("other", "Другие показатели " + str(side + 1), [val(i) for i in rows])
            )
        if kind == "dual_key":
            item.append(
                ("other", "Внутренняя ссылка " + str(side + 1), [keys[i] for i in rows])
            )
        all_decoys = rng.sample(list(decoys), rng.randint(2, 4))
        if kind in ("ordinary", "permuted", "integer", "changed", "same_totals"):
            item.append(("other", serial, [str(ix + 1) for ix in range(n)]))
        if kind in ("dates", "colliding", "legacy"):
            item.append(("other", "Дата", [f"{1 + i % 28:02}.11.2026" for i in rows]))
        for label in all_decoys:
            pool = [
                ["Узел " + str(rng.randrange(1, 5)) for _ in rows],
                [str(rng.randrange(0, 5)) for _ in rows],
                [str(rng.randrange(30000, 67000)) for _ in rows],
                ["А" + str(rng.randrange(10000)) for _ in rows],
                [str(rng.randrange(1000) / 10) for _ in rows],
            ]
            item.append(("other", label, rng.choice(pool)))
        rng.shuffle(item)
        headers = [col[1] for col in item]
        assert len(headers) == len(set(headers))
        profile_values = list(zip(*(col[2] for col in item), strict=True))
        target = tuple(
            next(i for i, c in enumerate(item) if c[0] == k) for k in ("key", "value")
        )
        answer.append(target)
        (t1 if not side else t2).append(
            Export("", ["Книга"], 0, "", headers, profile_values, None)
        )
    keys_correct = kind not in ("tiny", "dual_key", "independent")
    correct = keys_correct and kind not in ("mixed", "dual_value")
    key = (answer[0][0], answer[1][0]) if keys_correct else None
    amount = (answer[0][1], answer[1][1]) if correct else None
    return t1[0], t2[0], key, amount


def baseline(a, b):
    keys = []
    values = []
    units = set()
    for table in [a, b]:
        meta = table.metadata()
        keys.append(meta["suggest_key"])
        v = meta["suggest_value"]
        values.append(v)
        if v is not None and meta["units"][v]:
            units.add(meta["units"][v])
    if None in keys or None in values or len(units) > 1:
        return None
    return [list(x) for x in zip(keys, values, strict=True)]


def sample(seed, n, vocabulary):
    rng = random.Random(seed)
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        yield kind, example(rng, vocabulary, kind)


def data(seed, n, vocabulary):
    data = [[], []]
    for _, (left, right, key, value) in sample(seed, n, vocabulary):
        a, b = profile(left), profile(right)
        for i, target in enumerate((key, value)):
            if i == 1 and key is None:
                continue
            options = list(candidates(left, right, a, b, None if not i else key))
            if not options:
                continue
            data[i].append((options, target))
    return data


def export(net, limits=(2.0, 1.0)):
    params = [p.detach().numpy().flatten().tolist() for p in net.parameters()]
    return dict(
        zip(("w", "b", "u", "c"), params, strict=True),
        floor=[limits[0]],
        gap=[limits[1]],
    )


def estimate(data, params):
    items = []
    for options, target in data:
        scores = sorted(((score(x, params), pair) for pair, x in options), reverse=True)
        confidence = scores[0][0]
        spread = confidence - scores[1][0] if len(scores) > 1 else 100
        items.append((confidence, spread, scores[0][1] == target))
    return np.asarray(items)


def calibrate(items):
    conf, spread, correct = items.T
    best = None
    for floor in (
        -1.0,
        -0.5,
        -0.25,
        -0.1,
        0.0,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        8.0,
        10.0,
        12.0,
    ):
        for gap in (0.25, 0.5, 0.75, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0):
            accepted = (conf >= floor) & (spread >= gap)
            matches = int((accepted * correct).sum())
            wrong = int(accepted.sum()) - matches
            score = (matches - 50 * wrong, matches, -wrong, gap, floor)
            if not best or score > best[0]:
                best = (score, (floor, gap))
    return best


def train(train, dev, epochs):
    examples = [
        (features, int(key == candidate))
        for options, key in train
        for candidate, features in options
    ]
    x = torch.tensor([r[0] for r in examples], dtype=torch.float32)
    y = torch.tensor([r[1] for r in examples], dtype=torch.float32)
    net = nn.Sequential(nn.Linear(NFEATURES, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))
    opt = ShiraStep(net.parameters(), lr=0.007)
    ratio = (1 - y.mean()) / y.mean()
    track = []
    saved = None
    for epoch in range(1, epochs + 1):
        losses = []
        for rows in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(x[rows])[:, 0], y[rows], pos_weight=ratio
            )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        if epoch in (1, 3, 6, 10, 15, 20, 30, epochs):
            params = export(net)
            dev_est = estimate(dev, params)
            metric, limits = calibrate(dev_est)
            track.append(
                {
                    "epoch": epoch,
                    "loss": round(float(np.mean(losses)), 5),
                    "accepted": metric[1],
                    "wrong": -metric[2],
                    "floor": limits[0],
                    "gap": limits[1],
                }
            )
            if saved is None or metric[:3] > saved[0]:
                saved = (metric[:3], export(net, limits), epoch)
            print(len(y), track[-1], flush=True)
    return saved[1], {
        "pairs": len(examples),
        "positive": int(y.sum().item()),
        "epoch": saved[2],
        "history": track,
    }


def evaluate(seed, n, net, vocabulary):
    report = {}
    times = []
    for name, (a, b, key, value) in sample(seed, n, vocabulary):
        expected = (
            None
            if not key or not value
            else [list(pair) for pair in zip(key, value, strict=True)]
        )
        start = time.perf_counter()
        predicted = suggest(a, b, net)
        times.append((time.perf_counter() - start) * 1000)
        for method, answer in (("rules", baseline(a, b)), ("learned", predicted)):
            block = report.setdefault(method, {"total": Counter(), "profiles": {}})
            group = block["profiles"].setdefault(name, Counter())
            if answer == expected:
                result = "right" if expected else "declined"
            elif answer is None:
                result = "missed"
            else:
                result = "wrong" if expected else "unsafe"
            group[result] += 1
            block["total"][result] += 1
    return {
        "items": n,
        "seed": seed,
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        **report,
    }


def main(o):
    torch.set_num_threads(1)
    torch.manual_seed(o.seed)
    start = time.perf_counter()
    print("Подготовка таблиц", flush=True)
    train_data = data(o.seed, o.items, TRAIN)
    dev = data(o.seed + 1, o.dev, DEV)
    net = {"version": VERSION}
    stats = {
        "optimizer": "ShiraStep",
        "lr": 0.007,
        "seed": o.seed,
        "parameters": 2 * ((NFEATURES + 1) * WIDTH + WIDTH + 1),
        "train": o.items,
        "dev": o.dev,
    }
    for i, name in enumerate(["keys", "amounts"]):
        net[name], stats[name] = train(train_data[i], dev[i], o.epochs)
    stats["elapsed_s"] = round(time.perf_counter() - start, 3)
    weights = json.dumps(net, sort_keys=True, separators=(",", ":")).encode()
    stats["sha256"] = hashlib.sha256(weights).hexdigest()
    o.weights.write_bytes(weights)
    result = evaluate(o.seed + 2, o.dev, net, DEV)
    stats["dev_check"] = result
    print("Проверка", result["rules"]["total"], result["learned"]["total"], flush=True)
    o.out.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--items", type=int, default=4800)
    cli.add_argument("--dev", type=int, default=960)
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--seed", type=int, default=728661)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args())
