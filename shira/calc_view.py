"""Границы видимого листа среди панелей обычного окна Calc."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from statistics import median

import cv2
import numpy as np

from .calc_read import Grid, Unreadable


def indices(mask):
    starts = np.flatnonzero(mask)
    if starts.size == 0:
        return []
    step = np.flatnonzero(np.diff(starts) > 1)
    left, right = starts[np.r_[0, step + 1]], starts[np.r_[step, len(starts) - 1]]
    return np.rint((left + right) * 0.5).astype(np.int32).tolist()


@dataclass(frozen=True)
class View:
    grid: Grid

    @classmethod
    def locate(cls, frame):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise Unreadable("Требуется цветной кадр окна.")
        h, w = frame.shape[:2]
        if h < 580 or w < 740:
            raise Unreadable("Мало места для таблицы.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Длинные вертикальные линии под панелями инструментов. У таблицы
        # 4 равношироких столбца в начале листа, затем стандартный шаг.
        mid = cv2.inRange(gray, 131, 246)
        band = mid[min(round(h * 0.43), 360) : min(round(h * 0.77), 575)]
        projection = cv2.reduce(band, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
        xs = indices(projection.ravel() > 0.74 * 255 * len(band))
        cols = []
        for j in range(len(xs) - 3):
            u = xs[j : j + 4]
            dx = round((u[3] - u[0]) / 3)
            x0 = u[0] - dx
            if not 110 <= dx <= 245 or not 20 <= x0 <= 100:
                continue
            steps = [b - a for a, b in itertools.pairwise(u)]
            if max(steps) - min(steps) <= 2:
                cols.append((x0, *u))
        if len(cols) != 1:
            raise Unreadable("Не найдены четыре видимых столбца.")
        cols = cols[0]
        band = mid[:, cols[0] + 4 : cols[4] - 1]
        projection = cv2.reduce(band, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
        ys = indices(projection.ravel() > 0.67 * 255 * band.shape[1])
        # Только длинная непрерывная серия горизонтальных границ с шагом
        # 14..36 px. В первой строке рамка активной ячейки.
        for j in range(len(ys) - 6):
            head = ys[j : j + 7]
            steps = [b - a for a, b in itertools.pairwise(head)]
            dy = round(median(steps))
            if head[0] < 100 or not 14 <= dy <= 36 or max(steps) - min(steps) > 4:
                continue
            tail = ys[j : j + 18]
            for k in range(len(tail) - 1):
                if abs(tail[k + 1] - tail[k] - dy) > 4:
                    tail = tail[: k + 1]
                    break
            y0 = head[0] - dy
            # Разделитель заголовков имеет более тёмный цвет, чем сетка.
            region = gray[y0 - 3 : y0 + 4, cols[0] + 2 : cols[4] - 2]
            edges = np.flatnonzero((region < 180).mean(1) > 0.88)
            if len(edges) == 1:
                y0 += int(edges[0]) - 3
            return cls(Grid(tuple(cols), (y0, *tail)))
        raise Unreadable("Не найдена непрерывная сетка строк.")

    def page(self, image, *, stabilize=False):
        x, y = self.grid.xs[0] + 1, self.grid.ys[0] + 1
        area = image[y : self.grid.ys[-1] + 1, x : self.grid.xs[4] + 18].copy()
        focus = cv2.inRange(area, (212, 120, 0), (212, 120, 0))
        cv2.bitwise_or(area, (255, 255, 255), dst=area, mask=focus)
        if stabilize:
            # Маркер заполнения в правом нижнем углу может на несколько
            # пикселей закрыть красную волну правописания в начале
            # соседней ячейки. Фильтруем только такие пиксели у границ.
            for left in self.grid.xs[1:4]:
                band = area[:, left - x + 1 : left - x + 5]
                wave = cv2.inRange(band, (0, 0, 255), (254, 254, 255))
                rows, cols = np.where(wave)
                if len(rows):
                    limits = np.asarray(self.grid.ys[1:]) - y
                    near = np.abs(rows[:, None] - limits).min(1) <= 4
                    same = band[rows, cols, 0] == band[rows, cols, 1]
                    band[rows[near & same], cols[near & same]] = 255
        for col in self.grid.xs[1:]:
            # Синяя граница прикрывает правый край сглаженного глифа
            # соседней ячейки. Нормализуем только светлую кайму шириной
            # в один пиксель. Тёмный штрих остаётся видимым.
            edge = area[:, col - x - 1]
            fringe = (edge[:, 0] == 255) & (edge[:, 1] == 255) & (edge[:, 2] >= 191)
            if stabilize:
                edge[fringe] = 255
            area[:, col - x] = 204
        for row in self.grid.ys[1:]:
            area[row - y, :] = 204
        # Треугольник автофильтра и красное подчёркивание заголовков
        # меняются от фокуса. Отделяем текст заголовка до запятой.
        red = area[: self.grid.ys[1] - y, :, 2].copy()
        for j in range(4):
            l, _, r, _ = self.grid.rect(0, j)
            a = l - x
            b = r - x - red.shape[0] - 2
            red[:, b : r - x] = 255
            patch = red[:, a:b]
            _, _, stats, _ = cv2.connectedComponentsWithStats(
                (patch < 140).astype(np.uint8)
            )
            for xx, yy, ww, hh, _ in stats[1:]:
                if (
                    yy > 0.55 * len(patch)
                    and hh < 0.28 * len(patch)
                    and ww < 0.24 * len(patch)
                ):
                    patch[:, xx:] = 255
                    break
        cv2.cvtColor(red, cv2.COLOR_GRAY2BGR, dst=area[: len(red)])
        return area

    def screen(self, rect):
        x, y = self.grid.xs[0] + 1, self.grid.ys[0] + 1
        l, t, r, b = rect
        return x + l, y + t, x + r, y + b

    def selected(self, image, rect, *, advance=False):
        """Две видимые линии фокуса над ячейкой и под ней."""
        l, t, r, b = self.screen(rect)
        if advance:
            row = self.grid.ys.index(b)
            if row + 1 >= len(self.grid.ys):
                return False
            t, b = b + 1, self.grid.ys[row + 1]
        patch = image[max(0, t - 3) : b + 3, l + 4 : r - 4]
        if patch.shape[0] != b - t + 6 or patch.shape[1] < 24:
            return False
        blue = cv2.inRange(patch, (212, 120, 0), (212, 120, 0))
        bands = (blue != 0).mean(1) > 0.9
        return bool(bands[:3].any() and bands[-3:].any() and not bands[3:-3].any())

    def editor_below(self, image, rect, previous):
        """После Enter редактор ошибочно открылся в пустой строке ниже.

        Требуем одновременно пару значков отмены и подтверждения в строке
        формул и единственное изменение листа в виде каретки в нужном месте.
        """
        y0 = self.grid.ys[0]
        bar = image[y0 - 58 : y0 - 21, : min(self.grid.xs[1] + 90, 350)]
        red = cv2.findNonZero(cv2.inRange(bar, (0, 0, 200), (120, 115, 255)))
        green = cv2.findNonZero(cv2.inRange(bar, (0, 140, 0), (140, 225, 110)))
        if red is None or green is None:
            return False
        x1, y1, w1, h1 = cv2.boundingRect(red)
        x2, y2, w2, h2 = cv2.boundingRect(green)
        if (
            not 15 <= x2 - x1 <= 36
            or abs(y1 - y2) > 3
            or not all(9 <= n <= 20 for n in (w1, h1, w2, h2))
            or min(len(red), len(green)) < 16
        ):
            return False
        area = self.page(image, stabilize=True)
        if area.shape != previous.shape:
            return False
        l, _, r, b = rect
        row = self.grid.ys.index(self.screen(rect)[3])
        if row + 1 >= len(self.grid.ys):
            return False
        h = self.grid.ys[row + 1] - self.grid.ys[row]
        changed = np.any(area != previous, axis=2)
        # Одна вертикальная чёрная черта в начале пустой ячейки.
        return (
            bool((previous[b + 1 : b + h, l:r] == 255).all())
            and np.count_nonzero(changed) == h - 2
            and bool(changed[b + 1 : b + h - 1, l + 1].all())
            and bool((area[b + 1 : b + h - 1, l + 1] == 0).all())
        )


class NativePlanner:
    """Распознавание видимых ячеек. Вход — кадр клиентской области окна."""

    def __init__(self):
        from pathlib import Path

        from .calc_plan import Planner
        from .calc_read import Reader

        self.model = Planner()
        self.model.numbers = Reader(Path("models/calc_win.npz"))

    def page(self, frame, requested):
        return self.model.page(
            View.locate(frame).page(frame, stabilize=True), requested
        )


class NativeAgent:
    """Состояние ввода и проверка видимой рамки до и после Enter."""

    def __init__(self, planner, requested):
        from .calc_plan import Agent

        self.core = Agent(planner.model, requested)
        self.view = None
        self.cancelled = False
        self.recoveries = 0

    def click_point(self, event):
        """Повторяем внутри той же ячейки, вне зоны двойного щелчка."""
        x, y = event.edit.center()
        if self.core.retried:
            l, _, r, _ = event.edit.rect
            x = l + (r - l) * (1 if event.kind == "click" else 3) // 4
        return x, y

    @property
    def phase(self):
        return self.core.phase

    @property
    def corrections(self):
        return self.core.corrections

    @property
    def readback(self):
        return self.core.readback

    def next(self, image):
        from .calc_plan import Command

        if self.core.phase in ("done", "halted"):
            raise RuntimeError("Сеанс завершён.")
        try:
            view = View.locate(image)
            if self.view is None:
                self.view = view
            elif view != self.view:
                raise Unreadable("Изменилось положение ячеек.")
            if self.core.phase in ("clicked", "typed"):
                edit = self.core.plan.edits[self.core.index]
                rect = edit.rect
                if self.cancelled:
                    if not view.selected(
                        image, rect, advance=True
                    ) or not np.array_equal(
                        view.page(image, stabilize=True), self.core.previous
                    ):
                        raise Unreadable(
                            "После отмены редактора лист или фокус изменился."
                        )
                    self.cancelled = False
                    self.recoveries += 1
                    return Command("refocus", replace(edit, rect=view.screen(rect)))
                if not view.selected(image, rect, advance=self.core.phase == "typed"):
                    if (
                        self.core.phase == "clicked"
                        and self.core.retried
                        and not self.recoveries
                        and view.editor_below(image, rect, self.core.previous)
                    ):
                        self.cancelled = True
                        return Command("cancel")
                    raise Unreadable("Не видна рамка выбранной ячейки.")
            event = self.core.next(view.page(image, stabilize=True))
        except Unreadable:
            self.core.phase = "halted"
            raise
        if event.edit is None:
            return event
        return replace(
            event, edit=replace(event.edit, rect=view.screen(event.edit.rect))
        )
