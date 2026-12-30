"""Повторное чтение числовой части и знака валюты на одной строке.

Никаких валютных пересчётов. Поддерживается три кода ISO с необязательной
точкой в конце предложения. Не передавать ожидаемую валюту или сумму.
"""

from __future__ import annotations

import re

import numpy as np

from integrations.office.proof import cents
from integrations.office.receipt_words import patch
from shira.window_units import session

CODES = ("", "RUB", "USD", "EUR")
UNITS = {"RUB": "₽", "USD": "$", "EUR": "€"}
TAIL = re.compile(r"(.+?)[ \u00a0\u202f]+(rub|usd|eur)[.,]?", re.IGNORECASE | re.ASCII)
SIZES = (17, 20, 23)


class Currency:
    def __init__(self, model):
        self.net = session(model)
        info = self.net.get_inputs()[0]
        if (
            info.name != "ink"
            or info.shape[1:] != [1, 28, 64]
            or self.net.get_outputs()[0].shape[-1] != len(CODES)
        ):
            raise ValueError("Не тот классификатор трёхбуквенной валюты")

    def read(self, gray, box):
        batch = np.zeros((len(SIZES), 1, 28, 64), np.float32)
        for i, h in enumerate(SIZES):
            crop = patch(gray, box, h)
            if crop is None:
                return None
            batch[i, 0] = crop[:, 46:110]
        pred = self.net.run(None, {"ink": batch})[0]
        weights = np.exp(pred - pred.max(axis=1, keepdims=True))
        dist = weights / weights.sum(axis=1, keepdims=True)
        winners = dist.argmax(axis=1)
        if not winners[0] or not np.all(winners == winners[0]):
            return None
        scores = dist[:, winners[0]]
        if np.min(scores) < 0.75 or np.median(scores) < 0.93:
            return None
        return CODES[int(winners[0])]


def parse_code(raw):
    matched = TAIL.fullmatch(raw)
    if not matched:
        return None
    value = cents(matched[1])
    if value is not None:
        return value, matched[2].upper()
    return None


def candidate(secondary):
    valid = [parse_code(s) for s, p in secondary if p >= 0.85 and parse_code(s)]
    if len(valid) < 2 or len(set(valid)) != 1:
        return None
    return valid[0]


def variants(reader, gray, box, secondary):
    from integrations.office.receipt_scan import consensus, contains_number, number_part

    parsed = candidate(secondary)
    if parsed is None:
        return None
    value, code = parsed
    core = number_part(gray, box)
    if not core or not contains_number(gray, core, value):
        return None
    suffix = core[2], box[1], box[2], box[3]
    nums = reader.numbers.read(gray, [core], heights=(18, 20, 22, 24))[0]
    plain = []
    words = []
    for net, size in ((reader.caption, 22), (reader.table, 19), (reader.table, 24)):
        digits, letters = net._read(gray, [core, suffix], lambda: False, height=size)
        plain.append(digits)
        words.append(letters)
    if consensus(nums, plain) != (value, ""):
        return None
    answer = value, UNITS[code]
    predictions = {"full": answer}
    valid = [s.upper().rstrip(".,") for s, p in words if p >= 0.83]
    if any(s in UNITS and s != code for s in valid):
        return predictions
    if valid.count(code) >= 2:
        predictions["letters"] = answer
    if code in valid:
        predictions["one"] = answer
        if reader.currency.read(gray, suffix) == code:
            predictions["model"] = answer
    if "letters" in predictions or "model" in predictions:
        predictions["pair"] = answer
    return predictions
