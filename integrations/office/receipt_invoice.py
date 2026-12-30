"""Повторное чтение строки платежа на письмах с курсивом.

Вход не содержит суммы, денежной единицы, ключа документа и разметки.
Дополнительный декодер CTC имеет право отказаться или дать кандидата,
но число всегда сверяется с ответами других сетей и геометрией.
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .receipt_scan import (
    Reading,
    colon,
    components,
    contains_number,
    divide,
    lexical,
    neighbors,
    number_part,
    parse,
    repeated_ink,
    shapes,
    spelled_amount,
    within,
)


def magnitude(gray, core, cents):
    if cents >= 0:
        return core
    cuts = []
    for parts in shapes(gray, core):
        if len(parts) < 5:
            continue
        x, t, w, h = parts[0]
        height = float(np.median([p[3] for p in parts[1:]]))
        y = (t + h / 2 - core[1]) / (core[3] - core[1])
        right = parts[1][0]
        if (
            0.27 * height <= w <= 0.92 * height
            and h < 0.33 * height
            and w > h * 1.4
            and 0.30 < y < 0.70
            and 0.07 * height <= right - x - w < 0.79 * height
        ):
            cuts.append((x + w + right) // 2)
    if len(cuts) < 2 or max(cuts) - min(cuts) > 2:
        return None
    box = round(float(np.median(cuts))), core[1], core[2], core[3]
    return box if contains_number(gray, box, -cents) else None


def amount(reader, model, gray, box):
    core = number_part(gray, box)
    if not core:
        return None
    suffix = core[2], box[1], box[2], box[3]
    words = []
    unit = []
    for h in (18, 21, 24):
        text, code = model._read(gray, [box, suffix], lambda: False, height=h)
        words.append(text)
        unit.append(code)
    full = spelled_amount(words)
    if not full:
        return None
    value, sign = full
    raw = {"₽": "rub", "$": "usd", "€": "eur"}[sign]
    if sum(c.rstrip(".,") == raw and p >= 0.92 for c, p in unit) < 2:
        return None
    if not contains_number(gray, core, value):
        return None
    positive = magnitude(gray, core, value)
    if not positive:
        return None
    expected = (abs(value), "")
    votes = reader.numbers.read(gray, [positive], heights=(18, 20, 22, 24))[0]
    if any(parse(text) != expected for text, _ in votes):
        return None
    if sum(p >= 0.83 for _, p in votes) < 2:
        return None
    agreed = 0
    for net in (reader.table, reader.caption):
        answer, ending = net._read(gray, [positive, suffix], lambda: False, height=21)
        if answer[1] >= 0.86 and parse(answer[0]) not in (expected, None):
            return None
        if (
            answer[1] >= 0.89
            and parse(answer[0]) == expected
            and ending[1] >= 0.84
            and ending[0].rstrip(".,") == raw
        ):
            agreed += 1
    return full if agreed else None


def locate(reader, model, gray, boxes, query, previous):
    if previous.reason not in ("number", "absent", "label"):
        return previous
    target = lexical(query)
    if len(target) < 4 or not 2 <= len(boxes) <= 52:
        return previous
    labels = [b for b in boxes if len(neighbors(b, boxes)) == 1]
    if not labels or len(labels) > 24:
        return previous
    # Даже при отказе не открываем дополнительный граф для обычных чеков
    # без достаточно широкого пробела перед тремя знаками валюты.
    if not any(number_part(gray, neighbors(b, boxes)[0]) for b in labels):
        return previous
    if model is None:
        model = reader.invoice
    names = [colon(gray, b) or b for b in labels]
    texts = model._read(gray, names, lambda: False, height=22)
    ids = [i for i, (s, _) in enumerate(texts) if lexical(s) == target]
    if len(ids) != 1:
        return previous
    i = ids[0]
    # Короткие префиксы других подписей не сходятся с полным заголовком.
    if texts[i][1] < 0.90:
        return previous
    label = labels[i]
    if repeated_ink(gray, label, boxes):
        return previous
    for h in (18, 24):
        second = model._read(gray, names, lambda: False, height=h)
        if [k for k, (s, _) in enumerate(second) if lexical(s) == target] != ids:
            return previous
        if second[i][1] < 0.9:
            return previous
    if previous.reason == "number":
        original, _ = reader.target(gray, boxes, query)
        if original != label:
            return previous
    v = neighbors(label, boxes)[0]
    proposal = amount(reader, model, gray, v)
    return Reading("read", *proposal, label, v) if proposal else previous


def rows(reader, frame, allowed, preview):
    """Строки с подписями в исходном порядке. Без доступа к книге и цели.

    Список позволяет лишь заполнить поле подписи. После выбора ещё раз
    читается исходник и проверяется та же пара вырезок. Валюта и значение
    числом в список не передаются.
    """
    image = within(frame)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes, linked = divide(gray, components(gray))
    if not 2 <= len(boxes) <= 72:
        return []
    labels = sorted(
        [b for b in boxes if neighbors(b, boxes)], key=lambda x: (x[1], x[0])
    )
    if not labels or len(labels) > 20:
        return []
    cropped = [colon(gray, b) or b for b in labels]
    first, second = [
        net._read(gray, cropped, lambda: False, height=h)
        for net, h in ((reader.caption, 21), (reader.table, 23))
    ]
    counts = Counter()
    for pair in zip(first, second, strict=True):
        counts.update({lexical(s) for s, _ in pair})
    output = []
    budget = 720_000
    for box, (word, p), (other, q) in zip(labels, first, second, strict=True):
        label = word.rstrip(":.").strip().capitalize()
        if not 3 <= len(label) <= 45 or allowed.fullmatch(label) is None:
            continue
        key = lexical(label)
        if (
            counts[key] != 1
            or min(p, q) < 0.9
            or key != lexical(other)
            or repeated_ink(gray, box, boxes)
        ):
            continue
        rhs = neighbors(box, boxes)
        if len(rhs) != 1 or linked.get(box, rhs[0]) != rhs[0]:
            continue
        value = rhs[0]
        result = reader.number(gray, value)
        if not result and reader.invoices and number_part(gray, value):
            result = amount(reader, reader.invoice, gray, value)
        if not result or result[1] not in ("₽", "$", "€"):
            continue
        crop = preview(image, Reading("read", *result, box, value))
        if len(crop) > budget:
            continue
        budget -= len(crop)
        output.append({"label": label, "crop": crop})
        if len(output) == 6:
            break
    return output
