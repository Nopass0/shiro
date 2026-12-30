"""Независимое чтение строк кассовой печати по видимым штрихам."""

from __future__ import annotations

import cv2
import numpy as np

from shira.window_units import session

CHARS = "0123456789.,-=+ИТОГ#"
WIDTH = 176
HEIGHT = 32


def patch(gray, box, height=22, factor=1.0):
    x, y, r, b = box
    p = gray[y:b, x:r]
    if p.size < 32 or min(p.shape) < 6:
        return None
    # Рулон бумаги на светлом фоне. Рабочая зона по вертикали
    # содержит одну целую строку, по краям бывают зацепки соседних.
    lo, hi = np.percentile(p, (7, 79))
    if hi - lo < 32:
        return None
    ink = np.clip((hi - p.astype("f")) / (hi - lo), 0.0, 1.0)
    binary = ink > 0.44
    active = binary.sum(1) > max(1, p.shape[1] * 0.032)
    ys = np.flatnonzero(active)
    if ys.size < 5:
        return None
    spans = np.split(
        ys, np.flatnonzero(np.diff(ys) > max(1, round(0.07 * len(active)))) + 1
    )
    main = max(
        spans, key=lambda s: len(s) - 0.45 * abs(float(s.mean()) - 0.5 * len(active))
    )
    if len(main) < 5:
        return None
    top, end = main[0], main[-1] + 1
    xs = np.flatnonzero(binary[top:end].any(0))
    if len(xs) < 4:
        return None
    crop = ink[top:end, xs[0] : xs[-1] + 1]
    h, w = crop.shape
    scale = min(height / h, (WIDTH - 12) / (w * factor))
    output = cv2.resize(
        crop,
        (max(1, round(w * scale * factor)), max(1, round(h * scale))),
        interpolation=cv2.INTER_LINEAR,
    )
    return output


def decode(output):
    ids = output.argmax(2)
    keep = ids != 0
    keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    result = []
    for row, cl, mask in zip(output, ids, keep, strict=True):
        codes = cl[mask]
        if not len(codes):
            result.append(("", 0.0))
            continue
        logits = row[mask]
        best = logits.max(1, keepdims=True)
        scores = 1 / np.exp(logits - best).sum(axis=1)
        result.append(("".join(CHARS[k - 1] for k in codes), float(scores.min())))
    return result


class Thermal:
    def __init__(self, weights):
        self.net = session(weights)
        info = self.net.get_inputs()[0]
        if (
            info.name != "ink"
            or info.shape[1:] != [1, HEIGHT, WIDTH]
            or self.net.get_outputs()[0].shape[-1] != len(CHARS) + 1
        ):
            raise ValueError("Неподходящий алфавит печати")

    def read(self, gray, boxes, sizes=((20, 1.0), (24, 1.05))):
        if not 0 <= len(boxes) <= 180 or not 1 <= len(sizes) <= 6:
            raise ValueError("Слишком много слов")
        result = []
        for start in range(0, len(boxes), 16):
            group = boxes[start : start + 16]
            n = len(sizes)
            batch = np.zeros((len(group) * n, 1, HEIGHT, WIDTH), np.float32)
            for i, box in enumerate(group):
                for j, (height, factor) in enumerate(sizes):
                    ink = patch(gray, box, height, factor)
                    if ink is not None:
                        h, w = ink.shape
                        y = (HEIGHT - h) // 2
                        batch[i * n + j, 0, y : y + h, 5 : 5 + w] = ink
            rows = decode(self.net.run(None, {"ink": batch})[0])
            result += [rows[k : k + n] for k in range(0, len(rows), n)]
        return result
