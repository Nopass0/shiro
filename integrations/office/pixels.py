"""Повторное чтение дат, отрисованных с тонкими вертикальными штрихами."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from shira.office_recovery import AdaptiveShift
from shira.office_scan import OfficeSight
from shira.shift import confirms, key_cells, release


def dates(gray, nodes, stage, primary, secondary):
    """Используются только пиксели, без исходного поручения и ожидаемой даты.

    В Windows на малом кегле вертикальные штрихи «1» тоньше, чем в обучении.
    Оставляем дату второго OCR, если первичный согласился с ним при растяжении
    по горизонтали. Удвоение ширины упрощает повторное выделение штрихов.
    """
    import cv2

    cells = [
        m for m in key_cells(nodes, stage)[:40] if sum(c.isdigit() for c in m.text) >= 4
    ]
    if not cells:
        return nodes
    readings = secondary.read(gray, [(m.x, m.y, m.r, m.b) for m in cells])
    uncertain = [
        (m, word, conf)
        for m, (word, conf) in zip(cells, readings, strict=True)
        if conf >= 0.90 and release(word) and not confirms(m.text, release(word))
    ]
    if not uncertain:
        return nodes
    # Увеличиваем только полосу вокруг спорных строк.
    x = min(m.x for m, _, _ in uncertain)
    r = max(m.r for m, _, _ in uncertain)
    y = min(m.y for m, _, _ in uncertain)
    b = max(m.b for m, _, _ in uncertain)
    patch = gray[y:b, max(0, x - 2) : r + 2]
    scaled = cv2.resize(patch, None, fx=2, fy=1, interpolation=cv2.INTER_CUBIC)
    left = max(0, x - 2)
    boxes = [
        ((m.x - left) * 2, m.y - y, (m.r - left) * 2, m.b - y) for m, _, _ in uncertain
    ]
    reread = primary.read(scaled, boxes)
    fixed = {}
    for (m, word, conf), (visual, score) in zip(uncertain, reread, strict=True):
        if score >= 0.9 and confirms(visual, release(word)):
            fixed[m] = replace(m, text=word, conf=min(score, conf))
    return [fixed.get(m, m) for m in nodes]


class PortableShift(AdaptiveShift):
    """Изолированное расширение для платформенных шрифтов браузера."""

    def __init__(self, root=Path("models")):
        super().__init__(root, sight=PortableSight(root))
        self.sight.secondary = self.reader

    def __call__(self, png, request=None, *, clarification=""):
        self.sight.stage = self.stage if request is None else 0
        return super().__call__(png, request, clarification=clarification)


class PortableSight(OfficeSight):
    stage = 0

    def scan(self, png):
        import cv2

        image = super().scan(png)
        if self.stage in (6, 13):
            self.nodes = dates(
                cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                self.nodes,
                self.stage,
                self.index.reader,
                self.secondary,
            )
        return image
