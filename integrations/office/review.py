"""Последовательное выделение по новым кадрам. Здесь нет входных устройств."""

from dataclasses import dataclass

import cv2
import numpy as np

from shira.read_target import Word

from .choices import CaptionCache, signature, unit


def without_focus(frame):
    """Убрать только полностью замкнутую пунктирную рамку фокуса Win32.

    После щелчка ОС инвертирует каждый второй пиксель рамки. Пару
    горизонтальных цепочек подтверждаем на обеих вертикальных гранях.
    Внутри надписи и самого флажка искажений не вносим.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dx = cv2.absdiff(gray[:, :-1], gray[:, 1:])
    mask = cv2.morphologyEx(
        (dx > 112).astype("B"), cv2.MORPH_OPEN, np.ones((1, 17), "B")
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = sorted(
        (y, x, x + w)
        for x, y, w, h in map(cv2.boundingRect, contours)
        if h == 1
        and x > 0
        and y > 0
        and x + w + 1 < gray.shape[1]
        and y + 1 < gray.shape[0]
    )
    for t, l, r in lines[:50]:
        if r - l < 17:
            continue
        # Нижний край иногда пересекает выносные элементы букв.
        # Пунктир в такой строке может распасться на несколько цепочек.
        bottom = min(t + 56, gray.shape[0] - 1)
        rates = (dx[t + 10 : bottom, l:r] > 112).mean(1)
        for b in np.flatnonzero(rates > 0.68) + t + 10:
            cols = []
            for x in (l, r):
                region = gray[t : b + 1, x - 1 : x + 2]
                change = (cv2.absdiff(region[:-1], region[1:]) > 112).mean(0)
                if change.max() > 0.87:
                    cols.append(x + int(np.argmax(change)) - 1)
            if len(cols) != 2:
                continue
            left, right = cols
            if not (0 < left < right < gray.shape[1] - 1):
                continue
            area = gray[t, left : right + 1].astype(int)
            bg = gray[t - 1, left : right + 1].astype(int)
            # У GDI фокус инвертирует цвет, возвращаем ровно затронутые
            # пиксели и сохраняем под рамкой нижние части букв.
            difference = abs(area - bg)
            parity = int(np.argmax([difference[::2].mean(), difference[1::2].mean()]))
            yy, xx = np.indices((b - t + 1, right - left + 1))
            border = (yy == 0) | (xx == 0) | (yy == b - t) | (xx == right - left)
            flip = border & ((xx + yy) % 2 == parity)
            cleaned = frame.copy()
            cleaned[t : b + 1, left : right + 1][flip] ^= 255
            return cleaned
    return frame


@dataclass(frozen=True)
class Step:
    state: str
    x: int = 0
    y: int = 0
    label: str = ""
    checked: int = 0


class Review:
    """Один сеанс на первоначально пустой форме, только восприятие и решение."""

    def __init__(self, model, command):
        self.model = model
        self.command = command
        self.targets = None
        self.moves = {}
        self.cache = {}
        self.captions = CaptionCache(model)

    def next(self, frame):
        frame = without_focus(frame)
        options = self.captions.scan(frame)
        reply = self.model.policy.choose(options, self.command)
        if reply["reason"] == "missing" and hasattr(self.model, "reread"):
            options = self.model.reread(
                frame, options, self.cache, command=self.command
            )
            reply = self.model.policy.choose(options, self.command)
        if reply["reason"] != "ok":
            return Step(reply["reason"])
        by_point = {(c.x, c.y): c for c in options}
        if len(by_point) != len(options):
            return Step("ambiguous")
        chosen = [by_point[h["x"], h["y"]] for h in reply["hits"]]
        labels = tuple(
            (Word.parse(unit(h["label"])).look, signature(h["label"]))
            for h in reply["hits"]
        )
        if not labels or len(set(labels)) != len(labels):
            return Step("ambiguous")
        targets = frozenset(labels)
        if self.targets is None:
            if any(c.checked for c in options):
                return Step("already_set")
            self.targets = targets
        if targets != self.targets:
            return Step("changed")
        # Порядок и точки вправе поменяться. Уже выбранный пункт повторно
        # не нажимаем. Чужая отметка или новый состав цели прерывают сеанс.
        if any(c.checked and c not in chosen for c in options):
            return Step("unexpected")
        marks = sum(c.checked for c in chosen)
        for label, c, hit in zip(labels, chosen, reply["hits"], strict=True):
            if not c.checked:
                self.moves[label] = self.moves.get(label, 0) + 1
                if self.moves[label] > 2:
                    return Step("stalled")
                return Step("click", c.x, c.y, hit["label"], marks)
        return Step("done", checked=marks)
