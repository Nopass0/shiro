"""Групповое вычисление признаков без переходов по старым координатам."""

from __future__ import annotations

import struct

import numpy as np

from .sight import Mark, Sight, frames


def tones(image, boxes):
    """Те же признаки, что у Sight, с единым вызовом медианы на весь кадр."""
    import cv2

    patches = np.empty((len(boxes), 8, 18, 3), dtype=np.uint8)
    for patch, (x, y, r, b) in zip(patches, boxes, strict=True):
        cv2.resize(image[y:b, x:r], (18, 8), dst=patch, interpolation=cv2.INTER_AREA)
    x = patches.astype("f").reshape(len(patches), -1, 3)
    a = np.median(x, axis=1)
    return np.stack(
        (
            a.mean(1) / 255,
            np.ptp(a, axis=1) / 255,
            np.mean(np.abs(x - a[:, None, :]), axis=(1, 2)) / 128,
        ),
        1,
    ).tolist()


def batch_marks(image, parts, regions):
    """Строки и принадлежность к кнопкам вычисляются матрицами текущего кадра."""
    h, w = image.shape[:2]
    visible = [
        (round(x * w), round(y * h), round(r * w), round(b * h), s, p)
        for x, y, r, b, s, p in parts
        if s and p >= 0.53
    ]
    if not visible:
        return []
    boxes = [v[:4] for v in visible]
    tone = tones(image, boxes)
    left, top, right, bottom = np.asarray(boxes, np.int32).T[:, :, None]
    i, j = (left + right) // 2, (top + bottom) // 2
    same = (np.abs(j.T - j) < np.maximum(6, (bottom - top) * 0.52)) & (
        (right.T <= left) | (left.T >= right)
    )
    u, v, q, k = np.asarray(regions, np.int32).reshape(-1, 4).T
    enclosed = (u <= i) & (i <= q) & (v <= j) & (j <= k)
    fields = (
        (u - 5 <= left)
        & (left <= u + 16)
        & (bottom <= v)
        & (v <= bottom + 18)
        & (q - u >= 66)
        & (k - v >= 29)
        & (k - v <= 125)
    )
    out = []
    for idx, (x, y, r, b, text, conf) in enumerate(visible):
        neighbours = " ".join(visible[n][4] for n in np.flatnonzero(same[idx]))
        matches = np.flatnonzero(enclosed[idx])
        coverage = min(
            1.0,
            max(
                ((r - x) / (regions[n][2] - regions[n][0]) for n in matches),
                default=0.0,
            ),
        )
        color = tuple(tone[idx])
        out.append(
            Mark(
                x,
                y,
                r,
                b,
                text,
                conf,
                ((x + r) // 2, (y + b) // 2),
                False,
                bool(len(matches)),
                color,
                neighbours,
                coverage,
            )
        )
        candidates = [regions[n] for n in np.flatnonzero(fields[idx])]
        if candidates:
            x0, y0, x1, y1 = min(candidates, key=lambda a: (abs(a[0] - x), a[1]))
            out.append(
                Mark(
                    x,
                    y,
                    r,
                    b,
                    text,
                    conf,
                    ((x0 + x1) // 2, (y0 + y1) // 2),
                    True,
                    True,
                    color,
                    neighbours,
                )
            )
    return out


class OfficeSight(Sight):
    """После щелчка по полю нужна только проверка его фокуса."""

    field_only = False

    def scan(self, png):
        import cv2

        if not (
            isinstance(png, bytes)
            and 24 <= len(png) <= 12 * 1024**2
            and png.startswith(b"\x89PNG\r\n\x1a\n")
            and png[12:16] == b"IHDR"
            and all(16 <= d <= 4096 for d in struct.unpack(">II", png[16:24]))
        ):
            raise ValueError("viewport")
        image = cv2.imdecode(
            np.frombuffer(png, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if image is None:
            raise ValueError("viewport")
        self.shape = image.shape[:2]
        self.ranked = []
        if self.field_only:
            self.index.read_count = 0
            self.nodes = []
            self.regions = []
        else:
            self.regions = frames(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            self.nodes = batch_marks(image, self.index(image), self.regions)
        return image
