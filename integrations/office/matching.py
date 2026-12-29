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
# Сумма длин словарей в одном временном индексе, включая повторные ключи.
# Индекс ссылается на готовые строки профиля и не хранится между запросами.
INDEX_LIMIT = 32_768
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


def _amount(value, quantity):
    # Подмножество AMOUNT из totals. Без единиц, знака, пробелов и округления.
    if type(value) is str and len(value) <= 13 and value.isascii() and value.isdigit():
        return int(value) * 100
    try:
        return quantity(value)[0]
    except Invalid:
        return None


def aligned(left, right, a, b, *, fields=None):
    from .reconcile import quantity

    # Сопоставляем по тексту ключа с учётом регистра. Только однозначные пары.
    shared = sorted(a.unique.keys() & b.unique.keys())
    shared = [shared[i] for i in indices(len(shared))]
    rows = []
    for side, (table, label) in enumerate(((left, a), (right, b))):
        selected = [table.rows[label.unique[k]] for k in shared]
        target = [[] for _ in table.headers]
        for j in range(len(table.headers)) if fields is None else fields[side]:
            target[j] = [_amount(row[j], quantity) for row in selected]
        rows.append(target)
    return rows


def _blocks(columns):
    """Ни один индекс не содержит больше INDEX_LIMIT ссылок на ключи."""
    start = total = 0
    for j, values in enumerate(columns):
        if total + len(values) > INDEX_LIMIT:
            yield columns[start:j]
            start = j
            total = 0
        total += len(values)
    if start < len(columns):
        yield columns[start:]


def _count_block(result, left, block, step):
    # Разряд j равен |left[i] ∩ block[j]|. Переноса нет, так как
    # 2**step строго больше максимального размера левого множества.
    code = {}
    for j, values in enumerate(block):
        bit = 1 << (step * j)
        for key in values:
            if key in code:
                code[key] += bit
            else:
                code[key] = bit
    mask = (1 << step) - 1
    for source, out in zip(left, result, strict=True):
        number = sum(filter(None, map(code.get, source)))
        out.extend((number >> (step * j)) & mask for j in range(len(block)))


def overlaps(left, right):
    """Число общих значений для каждой пары столбцов с готовыми профилями."""
    if not left or not right:
        return [[] for _ in left]
    a, b = max(map(len, left)), max(map(len, right))
    if min(len(left), len(right)) < 6 or min(a, b) < 96 or max(a, b) > INDEX_LIMIT:
        return [[len(x.keys() & y.keys()) for y in right] for x in left]
    transpose = sum(map(len, left)) < sum(map(len, right))
    if transpose:
        left, right, a = right, left, b
    result = [[] for _ in left]
    for block in _blocks(right):
        _count_block(result, left, block, a.bit_length())
    if transpose:
        return [list(row) for row in zip(*result, strict=True)]
    return result


def features(a, b, series=None, *, overlap=None):
    """Признаки не меняются при перестановке входных файлов."""
    largest = max(len(a.unique), len(b.unique))
    smallest = min(len(a.unique), len(b.unique))
    if overlap is None:
        overlap = len(a.unique.keys() & b.unique.keys())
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
    def include(side, i, x):
        if keys is None:
            return x.rates[0] >= 0.5
        return i != keys[side] and x.unit is not None and x.rates[3] >= 0.8

    fields = [
        [i for i, x in enumerate(group) if include(side, i, x)]
        for side, group in enumerate((a, b))
    ]
    if not all(fields):
        return
    counts = overlaps(
        [a[i].unique for i in fields[0]], [b[j].unique for j in fields[1]]
    )
    series = (
        aligned(left, right, a[keys[0]], b[keys[1]], fields=fields) if keys else None
    )
    options = []
    for i, row in zip(fields[0], counts, strict=True):
        x = a[i]
        for j, n in zip(fields[1], row, strict=True):
            y = b[j]
            if keys:
                if x.unit and y.unit and x.unit != y.unit:
                    continue
            elif n < 3 or n / max(len(x.unique), len(y.unique), 1) < 0.35:
                continue
            data = None if series is None else (series[0][i], series[1][j])
            vector = features(x, y, data, overlap=n)
            if keys and (vector[-2] < 0.375 or vector[-1] < 0.7):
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
