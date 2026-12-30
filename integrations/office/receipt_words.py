"""Поиск печатной подписи на уже выделенной строке. Чисел в словаре нет."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from shira.quick_ocr import prepare
from shira.window_units import session

# Нулевая метка включает отвлекающие слова, числа и фрагменты строк.
# Остальные метки соответствуют только показанному написанию.
LABELS = (
    "",
    "Итого",
    "Итог",
    "К оплате",
    "Итого к оплате",
    "Всего",
    "Сумма",
    "Итого без НДС",
    "Итого с НДС",
    "Всего к оплате",
    "Оплачено",
    "Поступило",
    "Доход",
    "Расход",
    "Возврат",
    "Остаток",
    "Скидка",
    "Начислено",
    "К возврату",
    "Долг",
    "Безналичными",
    "Наличными",
    "Сдача",
    "К выдаче",
    "Подытог",
    "Сумма к оплате",
    "Сумма чека",
    "Задолженность",
    "НДС",
)
WIDTH = 156
HEIGHT = 28


def patch(gray, box, height=19):
    ink = prepare(gray, box, height, WIDTH - 8)
    if ink is None:
        return None
    h, w = ink.shape
    y = (HEIGHT - h) // 2
    x = (WIDTH - w) // 2
    image = np.zeros((HEIGHT, WIDTH), np.float32)
    image[y : y + h, x : x + w] = ink / 255
    return image


class Words:
    def __init__(self, root=Path("models")):
        self.model = session(root / "receipt_words.onnx")
        source = self.model.get_inputs()[0]
        if (
            source.name != "ink"
            or source.shape[1:] != [1, HEIGHT, WIDTH]
            or self.model.get_outputs()[0].shape[-1] != len(LABELS)
        ):
            raise ValueError("Не тот словарь подписей")

    def read(self, gray, boxes, *, height=19):
        if not 0 <= len(boxes) <= 360:
            raise ValueError("Лимит поля чтения")
        if not boxes:
            return np.zeros((0, len(LABELS)), np.float32)
        scores = []
        for i in range(0, len(boxes), 32):
            samples = boxes[i : i + 32]
            x = np.zeros((len(samples), 1, HEIGHT, WIDTH), np.float32)
            for j, box in enumerate(samples):
                im = patch(gray, box, height)
                if im is not None:
                    x[j, 0] = im
            out = self.model.run(None, {"ink": x})[0]
            exponent = np.exp(out - out.max(axis=1, keepdims=True))
            scores.append(exponent / exponent.sum(axis=1, keepdims=True))
        return np.concatenate(scores)
