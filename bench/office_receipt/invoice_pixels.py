"""Независимая проверка видимых вырезок после закрытого опыта со счётом.

Только для закреплённого рисунка этого стенда и его масштаба. Клиент этот
модуль не загружает. Применяется к готовым снимкам до публикации повтора.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from bench.office_proof.client import require

from .bundle import digest, read
from .invoice_client import bill, verify


def normalized(image):
    x, y, w, h = cv2.boundingRect((image < 146).astype(np.uint8))
    require(w >= 20 and h >= 10, "Нет читаемой вырезки")
    data = cv2.resize(image[y : y + h, x : x + w], (296, 44)).astype(np.float64)
    data -= data.mean()
    length = np.linalg.norm(data)
    require(length > 0, "Нет контраста")
    return data / length


def source():
    """Границы пяти пар в исходном учебном рисунке из render_bill."""
    page = cv2.imdecode(np.frombuffer(bill(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return [
        [normalized(page[y : y + 54, x - 5 : x + 395]) for x in (110, 766)]
        for y in range(201, 498, 74)
    ]


def compare(screen, expected, point=None):
    """Светлые области выделять без координат вырезок и чисел из OCR."""
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    regions = cv2.connectedComponentsWithStats((screen.min(-1) >= 204).astype(np.uint8))
    boxes = sorted(
        (int(y), int(x), int(w), int(h))
        for x, y, w, h, _ in regions[2][1:]
        if h > 17 and w > 28
    )
    require(len(boxes) == len(expected) * 2, "Неполная строка или лишняя вырезка")
    original = source()
    peaks, gaps = [], []
    for i, which in enumerate(expected):
        pair = sorted(boxes[2 * i : 2 * i + 2], key=lambda b: b[1])
        (y0, x0, w0, h0), (y1, x1, _, h1) = pair
        require(
            x0 + w0 < x1 and abs(y0 + h0 / 2 - y1 - h1 / 2) <= 3,
            "Подпись и число не стоят вместе",
        )
        if point is not None and i == len(expected) - 1:
            px, py = point
            require(
                x0 - 96 < px < x0 and y0 < py < y0 + h0,
                "Щелчок не относится к последней строке",
            )
        for column, (y, x, w, h) in enumerate(pair):
            piece = normalized(gray[y : y + h, x : x + w])
            scores = [float((piece * row[column]).sum()) for row in original]
            score = scores.pop(which)
            gap = score - max(scores)
            require(
                score >= 0.84 and gap >= 0.06,
                "Вырезка не соответствует своему участку исходного PNG",
            )
            peaks.append(score)
            gaps.append(gap)
    return {
        "count": len(peaks),
        "min_correlation": round(min(peaks), 5),
        "min_gap": round(min(gaps), 5),
    }


def audit(folder, events):
    cv2.setNumThreads(1)
    report = {}
    for stage, order in (
        ("difference", [2]),
        ("rows", list(range(5))),
        ("matched", [4]),
    ):
        indices = [
            i
            for i, e in enumerate(events)
            if e["kind"] == "frame" and e["detail"]["stage"] == stage
        ]
        require(len(indices) == 1, "Пропущен или повторён кадр")
        i = indices[0]
        point = None
        if stage == "rows":
            press = events[i + 1]
            require(
                press["kind"] == "driver"
                and press["detail"]["label"] == "К оплате"
                and press["ms"] >= events[i]["ms"],
                "Нарушен порядок выбора",
            )
            point = (press["detail"]["x"], press["detail"]["y"])
        content = read(folder / events[i]["detail"]["file"])
        view = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        require(
            view is not None and view.shape == (832, 892, 3), "Неизвестный масштаб окна"
        )
        report[stage] = {"sha256": digest(content), **compare(view, order, point)}
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--seed", type=int, required=True)
    options = args.parse_args()
    final = verify(options.folder, options.seed)
    require(
        final == json.loads(read(options.folder / "verified.json")), "Журнал изменён"
    )
    trace = json.loads(read(options.folder / "route.json"))
    print(json.dumps(audit(options.folder, trace["events"]), indent=2))
