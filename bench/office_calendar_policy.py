"""Можно ли предложить дату в качестве единственного ключа двух рядов?"""

import re
from collections import Counter
from datetime import date

from integrations.office.matching import (
    aligned,
    candidates,
    choose,
    profile,
    read_weights,
)
from integrations.office.matching import suggest as original


def calendar(column, length):
    # Не менять написание ключей при сверке. Реальные даты нужны, чтобы
    # отсеять номера с разделителями и повторы с разным написанием.
    if len(column.unique) != length:
        return False
    parsed = set()
    for raw in column.unique:
        match = re.fullmatch(r"([0-9]{1,4})([-./])([0-9]{1,2})\2([0-9]{1,4})", raw)
        if not match:
            return False
        a, _, m, b = match.groups()
        if len(a) == 4 and len(b) <= 2:
            y, d = a, b
        elif len(b) == 4 and len(a) <= 2:
            y, d = b, a
        else:
            return False
        try:
            parsed.add(date(int(y), int(m), int(d)))
        except ValueError:
            return False
    return len(parsed) == length


def date_like(a, b, key):
    return min(a[key[0]].rates[7], b[key[1]].rates[7]) >= 0.95


def ordinal(item):
    return item.rates[13] == 1 and item.header in {
        "п п",
        "порядок",
        "строка",
        "номер строки",
        "позиция",
        "нумерация",
        "n",
    }


def subset(a, b):
    # Когда короткий период полностью входит в длинный, доля общих дат
    # относительно длинного периода может быть сколь угодно малой.
    for i, x in enumerate(a):
        if x.rates[7] < 0.95:
            continue
        for j, y in enumerate(b):
            n = min(len(x.unique), len(y.unique))
            if y.rates[7] < 0.95 or n < 14:
                continue
            if len(x.unique.keys() & y.unique.keys()) == n:
                yield i, j


def agreement(left, right, *, ceiling=False):
    """Доля точных совпадений за вычетом ожидаемых при случайной перестановке."""
    pairs = [
        (x, y)
        for x, y in zip(left, right, strict=True)
        if x is not None and y is not None
    ]
    if len(pairs) < 6:
        return 0
    a = Counter(x for x, _ in pairs)
    b = Counter(y for _, y in pairs)
    n = len(pairs)
    common = sum(a[k] * b[k] for k in a)
    if common == n * n:
        return 0
    actual = sum(x == y for x, y in pairs)
    if ceiling:
        # Максимум совпадений по всем перестановкам фиксированных колонок.
        # При почти постоянном ряде малого числа совпадений недостаточно.
        limit = sum(min(a[k], b[k]) for k in a)
        extra = actual * n - common
        if limit * n <= common or extra < 8 * n:
            return 0
        return extra / (limit * n - common)
    return (actual * n - common) / (n * n - common)


def suggest(left, right, weights=None, *, periods=False, adjusted=False, ceiling=False):
    weights = weights or read_weights()
    a, b = profile(left), profile(right)
    available = list(candidates(left, right, a, b))
    base = original(left, right, weights)
    proposed = tuple(row[0] for row in base) if base else None
    if (
        proposed
        and max(a[proposed[0]].rates[9], b[proposed[1]].rates[9])
        and not date_like(a, b, proposed)
        and max(a[proposed[0]].rates[13], b[proposed[1]].rates[13]) < 0.9
    ):
        # В явных полях номеров операций ключ обычно задан точнее.
        return base
    dates = [k for k, _ in available if date_like(a, b, k)]
    if periods:
        dates = list(dict.fromkeys([*dates, *subset(a, b)]))
    if not dates:
        return base
    unique = [
        k
        for k in dates
        if calendar(a[k[0]], len(left.rows)) and calendar(b[k[1]], len(right.rows))
    ]
    if not unique:
        return None if proposed in dates else base
    if len(unique) != 1:
        return None
    day = unique[0]
    options = [
        (key, vector)
        for key, vector in candidates(left, right, a, b, day)
        if not (ordinal(a[key[0]]) and ordinal(b[key[1]]))
    ]
    values = choose(options, weights["amounts"])
    strong = [k for k, vector in options if vector[-4] >= 0.4]
    if not strong:
        return None if proposed in dates else base
    if len(strong) != 1 or values != strong[0]:
        return None
    if next(v for p, v in options if p == values)[-4] < 0.6:
        return None
    # Дата и другой код могут одинаково хорошо объяснять каждую сумму.
    # Без дополнительной информации нельзя выбрать один из них.
    for key, _ in available:
        if key == day or key == values:
            continue
        x, y = a[key[0]], b[key[1]]
        if min(x.rates[3], y.rates[3]) < 0.8:
            return None
    if adjusted or ceiling:
        first, second = aligned(left, right, a[day[0]], b[day[1]])
        actual = first[values[0]]
        measured = second[values[1]]
        if agreement(actual, measured) < 0.6 and not (
            ceiling and agreement(actual, measured, ceiling=True) >= 0.87
        ):
            return None
    return [list(t) for t in zip(day, values, strict=True)]
