"""Зрение и краткая память одного задания. Доступны только кадры и токены цели.

Модуль не импортирует генератор форм, транспорт, имена окон и файлы задания.
Страница не сохраняется и заголовки вкладок не учитываются. Для линейной
последовательности переходов нет привязки к порядку появления экранов.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from shira.office_request import PROJECTS, SENDERS
from shira.read_target import Word, bits, lcs
from shira.window_units import CaptionReader

from .readings import RasterReader


@dataclass(frozen=True)
class Item:
    text: str
    score: float
    x: int
    y: int


def buttons(gray):
    """Кандидаты по замкнутым контурам без указания цвета и положения."""
    height, width = gray.shape
    # Обе грани рамки в один пиксель дают равный градиент в соседних
    # точках. Без подавления немаксимумов сохраняется замкнутый контур.
    boundaries = cv2.compare(
        cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)),
        15,
        cv2.CMP_GT,
    )
    shapes = cv2.findContours(boundaries, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    boxes = []
    for contour in shapes:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            h < 23
            or h > 0.22 * height
            or w > 0.77 * width
            or w / h < 1.6
            or w / h > 16
            or cv2.contourArea(contour) < 0.77 * w * h
            or x <= 2
            or y <= 2
            or x + w + 1 >= width
            or y + h + 1 >= height
        ):
            continue
        if any(
            abs(a + w0 // 2 - x - w // 2) < 6 and abs(b + h0 // 2 - y - h // 2) < 6
            for a, b, w0, h0 in boxes
        ):
            continue
        boxes.append((x, y, w, h))
        if len(boxes) > 40:
            return []
    return sorted(boxes, key=lambda xywh: (xywh[1], xywh[0]))


def key(label):
    return Word.parse(label).look


class Vision:
    def __init__(self, reader=None):
        self.reader = (
            reader
            if reader is not None
            else CaptionReader("models/window_caption.onnx")
        )

    def scan(self, bgr, recheck=False):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        slots = buttons(gray)
        patches = []
        for x, y, w, h in slots:
            side = min(w // 8, max(6, h // 4))
            gap = max(4, h // 6)
            # Текст может занимать < 2% большой кнопки. Сначала находим
            # его границы относительно медианного оттенка этой кнопки,
            # иначе подготовка малоконтрастного текста отбрасывает буквы.
            left, top = x + side, y + gap
            patch = gray[top : y + h - gap, left : x + w - side]
            point = int(np.median(patch[::3, ::5]))
            a, b, c, d = cv2.boundingRect(
                cv2.compare(cv2.absdiff(patch, point), 18, cv2.CMP_GT)
            )
            patches.append(
                (left + a - 3, top + b - 3, left + a + c + 3, top + b + d + 3)
            )
        reader = RasterReader(self.reader) if recheck else self.reader
        values = reader.labels(gray, patches, lambda: False)
        return [
            Item(text, round(score, 4), x + w // 2, y + h // 2)
            for (text, score), (x, y, w, h) in zip(values, slots, strict=True)
        ]


@dataclass(frozen=True)
class Action:
    kind: str
    label: str = ""
    reason: str = ""
    x: int = 0
    y: int = 0
    retry: bool = False


class Actor:
    def __init__(self, vision, goal):
        self.vision = vision
        self.wanted = {
            "project": {key(PROJECTS[goal["project"]])},
            "sender": {key(SENDERS[goal["sender"]])},
            "approval": {key("Согласовано")},
            "section": {key("Вложения")},
            "group": {key(("Районы", "Бригады")[goal["group"]])},
            "download": {key(q) for q in ("Скачать", "Выгрузить", "Получить")},
        }
        self.done = set()
        self.last = ""
        self.clicked = set()
        self.closed = False

    def pick(self, items):
        if self.closed:
            return Action("stop", reason="closed")
        choices = [
            (k, item)
            for item in items
            for k, queries in self.wanted.items()
            if key(item.text) in queries
        ]
        if len(choices) != 1:
            return Action("stop", reason="ambiguous" if choices else "missing")
        if any(not entry.text or entry.score < 0.77 for entry in items):
            return Action("stop", reason="unreadable")
        kind, spot = choices[0]
        # Одна копия подписи может распознаться с небольшим искажением.
        # Близкое совпадение способно только запретить ввод.
        candidate = key(spot.text)
        mask = bits(candidate)
        for other in items:
            if other is spot:
                continue
            alt = key(other.text)
            if (
                max(len(candidate), len(alt)) - lcs(mask, alt) <= 1
                and min(len(candidate), len(alt)) >= 3
            ):
                return Action("stop", reason="ambiguous")
        if spot.score < 0.9:
            return Action("stop", reason="uncertain")
        if kind in self.done or self.last == "download":
            return Action("stop", reason="replay")
        progress = self.done | ({self.last} if self.last else set())
        if kind == "download" and progress != self.wanted.keys() - {"download"}:
            return Action("stop", reason="early")
        if kind == self.last and kind in self.clicked:
            return Action("stop", reason="stalled")
        return Action(kind, spot.text, "", spot.x, spot.y, kind == self.last)

    def accepted(self, decision):
        if decision.kind == "stop":
            self.closed = True
            return
        if decision.retry:
            self.clicked.add(decision.kind)
        elif self.last:
            self.done.add(self.last)
        self.last = decision.kind
        self.closed = self.last == "download"

    def read(self, pixels):
        frame = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Нет изображения")
        items = self.vision.scan(frame)
        proposal = self.pick(items)
        if proposal.reason == "missing" and any(
            len(m.text) >= 4 and m.score >= 0.82 for m in items
        ):
            # Одинаковые соседние цели и низкую уверенность не исправляем.
            # Если точной цели не видно, повторно читаем все слова на
            # разных проекциях и вновь требуем единственного совпадения.
            items = self.vision.scan(frame, recheck=True)
            proposal = self.pick(items)
        return proposal, items
