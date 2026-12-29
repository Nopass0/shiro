"""Датчик фокуса для учебного стенда. Веса не содержат координат полей."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .sight import frames, logits


def field_rect(image, x, y, regions=None):
    """Ищем границу поля, которое выбрал ранжировщик текущего кадра."""
    import cv2

    h, w = image.shape[:2]
    boxes = (
        regions
        if regions is not None
        else frames(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    )
    return min(
        (
            (u, v, r, b)
            for u, v, r, b in boxes
            if 8 <= u < x < r <= w - 8
            and 8 <= v < y < b <= h - 8
            and r - u >= 112
            and 29 <= b - v <= 125
        ),
        key=lambda a: (a[2] - a[0]) * (a[3] - a[1]),
        default=None,
    )


def edges(image, box):
    """Профили четырёх сторон от внешнего края внутрь поля.

    Цветовую тему, длину, координаты и назначение поля не используем.
    Углы и центральная часть с текстом не попадают в признаки.
    """
    x, y, r, b = box
    sides = [
        image[y - 6 : y + 4, x + 12 : r - 12],
        image[b - 4 : b + 6, x + 12 : r - 12][::-1],
        image[y + 10 : b - 10, x - 6 : x + 4].transpose(1, 0, 2),
        image[y + 10 : b - 10, r - 4 : r + 6][:, ::-1].transpose(1, 0, 2),
    ]
    rgb = np.asarray([np.median(side, axis=1) for side in sides], dtype="f")
    return np.concatenate([np.ptp(rgb, 2), 255 - rgb.mean(2)], axis=1) / 255


def fingerprint(frame):
    return sha256(np.ascontiguousarray(frame)).digest()


def inset(image, rect, search):
    x, y, r, b = rect
    # В полях поиска исключаем лупу и значок сброса.
    return image[y + 5 : b - 5, x + (34 if search else 6) : r - (28 if search else 6)]


@dataclass(frozen=True)
class Probe:
    box: tuple
    shape: tuple
    point: tuple
    search: bool
    before: bytes
    content: np.ndarray
    border: np.ndarray

    @classmethod
    def at(cls, image, action, *, search, regions=None):
        import cv2

        x, y = action["x"], action["y"]
        box = field_rect(image, x, y, regions)
        if box is None:
            return None
        content = cv2.cvtColor(inset(image, box, search), cv2.COLOR_BGR2GRAY)
        if int(np.count_nonzero(content < 90)) > 4:
            return None
        return cls(
            box,
            image.shape,
            (x, y),
            search,
            fingerprint(image),
            content,
            edges(image, box),
        )

    def change(self, image):
        import cv2

        current = cv2.cvtColor(inset(image, self.box, self.search), cv2.COLOR_BGR2GRAY)
        return int(np.count_nonzero(cv2.absdiff(current, self.content) > 48))


class Focus:
    def __init__(self, root=Path("models")):
        with np.load(root / "office_focus.npz", allow_pickle=False) as data:
            self.w = dict(data)

    def scores(self, before, after):
        x = np.concatenate([before, after], axis=-1)
        return 1 / (1 + np.exp(-np.clip(logits(x, self.w), -30, 30)))

    def confirmed(self, probe, image):
        if probe is None or image.shape != probe.shape:
            return False
        p = self.scores(probe.border, edges(image, probe.box))
        return bool((p >= 0.95).all())
