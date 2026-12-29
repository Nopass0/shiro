"""Подсказка по двум таблицам. Работает без сторонних библиотек.

Профили остаются в памяти процесса расчёта. В сети нет строковых словарей,
номеров полей, имён файлов, ключей, сумм или ветки сохранения результата.
"""

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .totals import Invalid, text

WEIGHTS = Path(__file__).resolve().parents[2] / "models/office_pair.json"
DIGEST = "8210256cd4f43d07eea9c3b1fb9aab94ed6dbe624e4ec2762556c413fd60b1b5"
WIDTH = 12
VERSION = 1
NFEATURES = 44
MAX_EXAMPLES = 256
MISSING = "Не удалось однозначно подобрать поля. Выбери их вручную."


@dataclass
class Profile:
    header: str
    unique: dict
    rates: tuple
    unit: str | None


def indices(count):
    """Выбрать равномерно распределённые строки для оценки типов значений."""
    if count <= MAX_EXAMPLES:
        return range(count)
    return [i * (count - 1) // (MAX_EXAMPLES - 1) for i in range(MAX_EXAMPLES)]


def profile(table):
    # Локальный импорт сохраняет независимость обычной ручной сверки от весов.
    from .reconcile import IDENTIFIER, MEASURE, explicit_unit, quantity

    result = []
    sample = indices(len(table.rows))
    for col, label in enumerate(table.headers):
        keys = [text(row[col]) for row in table.rows]
        repeated = Counter(key for key in keys if key and len(key) <= 120)
        unique = {k: i for i, k in enumerate(keys) if repeated[k] == 1}
        unit = explicit_unit(label)
        serial = 0
        count, number, is_fraction, zeros, negative, date, source = 0, 0, 0, 0, 0, 0, 0
        for i in sample:
            raw = keys[i]
            if not raw:
                continue
            count += 1
            date += bool(re.fullmatch(r"\d{1,4}[./-]\d\d?[./-]\d{1,4}", raw))
            zeros += bool(re.fullmatch(r"0\d+", raw))
            try:
                v, found = quantity(table.rows[i][col])
            except Invalid:
                continue
            if v is None:
                continue
            if found:
                source += 1
                if unit is not None:
                    unit = found if not unit or found == unit else None
            serial += v == (i + 1) * 100 or v == i * 100
            number += 1
            is_fraction += bool(v % 100)
            negative += v < 0
        n = max(count, 1)
        rates = (
            len(unique) / len(keys),
            len(repeated) / len(keys),
            count / len(sample),
            number / n,
            is_fraction / n,
            zeros / n,
            negative / n,
            date / n,
            source / n,
            float(bool(IDENTIFIER.search(label))),
            float(bool(MEASURE.search(label))),
            float(bool(unit)),
            float(unit is not None),
            serial / n,
        )
        header = " ".join(re.findall(r"[a-zа-яё0-9]+", label.casefold()))
        result.append(Profile(header, unique, rates, unit))
    return result


def aligned(left, right, a, b):
    from .reconcile import quantity

    # Сопоставляем по тексту ключа с учётом регистра. Только однозначные пары.
    shared = [
        (a.unique[k], b.unique[k]) for k in sorted(a.unique.keys() & b.unique.keys())
    ]
    shared = [shared[i] for i in indices(len(shared))]
    rows = []
    for table, side in [(left, 0), (right, 1)]:
        target = []
        for j in range(len(table.headers)):
            values = []
            for s in shared:
                try:
                    v = quantity(table.rows[s[side]][j])[0]
                except Invalid:
                    v = None
                values.append(v)
            target.append(values)
        rows.append(target)
    return rows


def features(a, b, series=None):
    """Признаки не меняются при перестановке входных файлов."""
    joint = a.unique.keys() & b.unique.keys()
    largest = max(len(a.unique), len(b.unique))
    smallest = min(len(a.unique), len(b.unique))
    overlap = len(joint)
    rates = tuple(min(x, y) for x, y in zip(a.rates, b.rates, strict=True))
    ends = tuple(max(x, y) for x, y in zip(a.rates, b.rates, strict=True))
    match = 0
    relative = 0.0
    support = 0
    if series is not None:
        left, right = series
        for x, y in zip(left, right, strict=True):
            if x is None or y is None:
                continue
            support += 1
            match += x == y
            relative += 1 - min(1, abs(x - y) / max(1, abs(x), abs(y)))
    return (
        *rates,
        *ends,
        overlap / max(largest, 1),
        overlap / max(smallest, 1),
        min(1, overlap / 8),
        float(a.header == b.header and bool(a.header)),
        float(bool(a.unit) and a.unit == b.unit),
        float(bool(a.unit) and bool(b.unit) and a.unit != b.unit),
        match / max(support, 1),
        relative / max(support, 1),
        min(1, support / 8),
        0 if series is None else support / max(1, len(series[0])),
    )


def candidates(left, right, a, b, keys=None):
    series = aligned(left, right, a[keys[0]], b[keys[1]]) if keys else None
    options = []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if keys:
                if i == keys[0] or j == keys[1] or x.unit is None or y.unit is None:
                    continue
                if x.unit and y.unit and x.unit != y.unit:
                    continue
                if min(x.rates[3], y.rates[3]) < 0.8:
                    continue
            else:
                if (
                    min(x.rates[0], y.rates[0]) < 0.5
                    or not x.unique.keys() & y.unique.keys()
                ):
                    continue
            data = None if series is None else (series[0][i], series[1][j])
            vector = features(x, y, data)
            if keys and (vector[-2] < 0.375 or vector[-1] < 0.7):
                continue
            if not keys and (vector[-8] < 0.375 or vector[-10] < 0.35):
                continue
            options.append(((i, j), vector))
    if not options:
        return
    # Если совпадают почти все цены, их можно принять за сами номера.
    # Подсказываем модели, насколько другие колонки объясняют те же признаки.
    axes = (0, 3, 13, -10, -4, -3)
    top = [sorted((v[ix] for _, v in options), reverse=True)[:2] for ix in axes]
    for pair, v in options:
        delta = tuple(
            v[ix] - (values[1] if len(values) > 1 and values[0] == v[ix] else values[0])
            for ix, values in zip(axes, top, strict=True)
        )
        yield pair, (*delta, *v)


def read_weights(path=WEIGHTS):
    with path.open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise Invalid(MISSING)
    obj = json.loads(raw)
    if not isinstance(obj, dict) or obj.get("version") != VERSION:
        raise Invalid(MISSING)
    for name in ["keys", "amounts"]:
        params = obj[name]
        expected = {
            "w": WIDTH * NFEATURES,
            "b": WIDTH,
            "u": WIDTH,
            "c": 1,
            "gap": 1,
            "floor": 1,
        }
        for field, length in expected.items():
            v = params[field]
            if len(v) != length or not all(
                type(x) in (int, float) and abs(x) <= 100 for x in v
            ):
                raise Invalid(MISSING)
    return obj


def score(vector, model):
    w = model["w"]
    logits = model["c"][0]
    for i, (bias, u) in enumerate(zip(model["b"], model["u"], strict=True)):
        row = w[i * NFEATURES : (i + 1) * NFEATURES]
        hidden = bias + sum(x * y for x, y in zip(row, vector, strict=True))
        logits += u * max(0.0, hidden)
    return logits


def choose(vectors, model):
    ranked = sorted(
        ((score(v, model), indices) for indices, v in vectors), reverse=True
    )
    if not ranked:
        return None
    best, indices = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else -math.inf
    if best < model["floor"][0] or best - second < model["gap"][0]:
        return None
    return indices


def suggest(left, right, weights=None):
    weights = weights or read_weights()
    a, b = profile(left), profile(right)
    keys = choose(candidates(left, right, a, b), weights["keys"])
    if keys is None:
        return None
    options = list(candidates(left, right, a, b, keys))
    amounts = choose(options, weights["amounts"])
    if amounts is None:
        return None
    # Несколько независимых согласованных показателей могут быть одинаково
    # правдоподобны. Выбор, например, между ценой и выручкой остаётся за человеком.
    for pair, vector in options:
        if pair == amounts:
            if vector[-4] < 0.4:
                return None
        elif vector[-4] >= 0.6:
            return None
    return [[key, m] for key, m in zip(keys, amounts, strict=True)]
