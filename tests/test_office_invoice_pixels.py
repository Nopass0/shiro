"""Тест независимой сверки вырезок, без чтения протокола приложения."""

import cv2
import numpy as np
import pytest

from bench.office_receipt.invoice_client import bill
from bench.office_receipt.invoice_pixels import compare


def surface(swap=False):
    page = cv2.imdecode(np.frombuffer(bill(), np.uint8), cv2.IMREAD_COLOR)
    target = np.full((400, 800, 3), 16, dtype=np.uint8)
    for i in range(5):
        y = 201 + 74 * i
        target[i * 60 : i * 60 + 54, 116:436] = page[y : y + 54, 105:425]
        if swap and i in (2, 4):
            y = 201 + 74 * (6 - i)
        target[i * 60 : i * 60 + 54, 455:635] = page[y : y + 54, 761:941]
    return target


def test_requires_pairs_and_right_click_row():
    report = compare(surface(), list(range(5)), (66, 260))
    assert report["count"] == 10 and report["min_correlation"] > 0.99
    with pytest.raises(ValueError, match="не относится"):
        compare(surface(), list(range(5)), (66, 200))
    with pytest.raises(ValueError, match="не соответствует"):
        compare(surface(swap=True), list(range(5)), (66, 260))
    with pytest.raises(ValueError, match="Неполная"):
        compare(surface()[:230], list(range(5)), (66, 260))
    with pytest.raises(ValueError, match="Нет читаемой"):
        bad = surface()
        bad[:54, 455:635] = 255
        compare(bad, list(range(5)), (66, 260))
