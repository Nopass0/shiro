"""Попарный способ в версии 0426c04 для сравнения с текущей подсказкой."""

from integrations.office.matching import (
    choose,
    features,
    indices,
    profile,
    read_weights,
)
from integrations.office.totals import Invalid


def aligned(left, right, a, b):
    from integrations.office.reconcile import quantity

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
