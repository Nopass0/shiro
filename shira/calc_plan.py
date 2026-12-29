"""Подсчёт итогов и ограниченный ввод по снимкам страницы Calc."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calc_read import Grid, Reader, Unreadable
from .quick_ocr import QuickReader
from .sight import plain

GROUPS = ("Район", "Бригада")
COLUMNS = ("Заказов", "Объём", "Сумма")
TITLES = {plain(name): name for name in (*GROUPS, *COLUMNS, "Итого")}
TITLES[plain("Сумма р")] = "Сумма"


@dataclass(frozen=True)
class Edit:
    header: str
    before: int | None
    value: int
    rect: tuple[int, int, int, int]

    def center(self):
        x, y, r, b = self.rect
        return (x + r) // 2, (y + b) // 2


@dataclass(frozen=True)
class Plan:
    edits: tuple[Edit, ...]
    rows: int
    headers: tuple[str, ...]
    observed: tuple[int | None, ...] = ()


class Planner:
    def __init__(self, folder=Path("models")):
        self.numbers = Reader(folder / "calc.npz")
        self.titles = QuickReader(folder / "display.onnx", punctuation=False)

    def page(self, frame, requested):
        if (
            not requested
            or len(set(requested)) != len(requested)
            or set(requested) - set(COLUMNS)
        ):
            raise Unreadable("Укажи неповторяющиеся названия числовых столбцов.")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise Unreadable("Требуется снимок листа BGR.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        grid = Grid.locate(gray)
        # Красный канал подавляет красную волну проверки правописания.
        red = np.ascontiguousarray(frame[:, :, 2])
        boxes = []
        for j in range(4):
            x, y, r, b = grid.rect(0, j)
            # Значок автофильтра занимает квадрат высотой в строку.
            boxes.append((x, y, r - (b - y), b))
        titles = self.titles.read(red, boxes)
        headers = tuple(TITLES.get(plain(word)) for word, _ in titles)
        groups = set(headers).intersection(GROUPS)
        if len(groups) != 1 or set(headers) != groups.union(COLUMNS):
            raise Unreadable("Не найдены четыре заголовка таблицы.")
        group = headers.index(next(iter(groups)))
        filled = [
            i
            for i in range(1, len(grid.ys) - 1)
            if (grid.at(red, i, group) < 160).any()
        ]
        if len(filled) < 2 or filled != list(range(1, len(filled) + 1)):
            raise Unreadable("Пропущена строка данных или нет итога.")
        last = filled[-1]
        if (
            last + 2 >= len(grid.ys)
            or (red[grid.ys[last + 1] + 1 :, :] < 160).any()
            or (red[:, grid.xs[4] + 1 :] < 160).any()
        ):
            raise Unreadable("Часть таблицы скрыта или рядом есть другие данные.")
        label = self.titles.read(red, [grid.rect(last, group)])[0][0]
        if plain(label) != plain("Итого"):
            raise Unreadable("Нет подписи «Итого» в последней строке.")
        cols = [headers.index(name) for name in COLUMNS]
        cells = [grid.at(gray, i, j) for j in cols for i in range(1, last + 1)]
        values = self.numbers.read(cells)
        edits = {}
        for k, j in enumerate(cols):
            data = values[k * last : (k + 1) * last]
            if None in data[:-1]:
                raise Unreadable("Пустое значение в исходных строках.")
            total = sum(data[:-1])
            if total >= 100_000_000:
                raise Unreadable("Сумма больше восьми разрядов.")
            if data[-1] != total:
                name = headers[j]
                edits[name] = Edit(name, data[-1], total, grid.rect(last, j))
        return Plan(
            tuple(edits[name] for name in requested if name in edits),
            last - 1,
            headers,
            tuple(values[last - 1 :: last]),
        )


@dataclass(frozen=True)
class Command:
    kind: str
    edit: Edit | None = None


class Agent:
    """Один лист на экземпляр. На шаге доступен только текущий кадр."""

    def __init__(self, planner, requested):
        self.planner = planner
        self.requested = tuple(requested)
        self.plan = None
        self.index = 0
        self.phase = "start"
        self.previous = None
        self.retried = False
        self.corrections = 0
        self.readback = []

    def next(self, image):
        if self.phase in ("done", "halted"):
            raise RuntimeError("Сеанс завершён.")
        phase, self.phase = self.phase, "halted"
        if phase == "start":
            self.plan = self.planner.page(image, self.requested)
        elif self.previous.shape != image.shape or self.previous.dtype != image.dtype:
            raise Unreadable("Изменился размер или формат кадра.")
        elif phase == "clicked":
            # Calc не отрисовывает курсор в paintTile. После события щелчка
            # проверяем отсутствие изменений содержимого. Сам фокус не виден.
            if not np.array_equal(image, self.previous):
                raise Unreadable("Между щелчком и набором изменился лист.")
            self.phase = "typed"
            return Command("type", self.plan.edits[self.index])
        elif phase == "typed":
            edit = self.plan.edits[self.index]
            x, y, r, b = edit.rect
            delta = cv2.absdiff(image, self.previous)
            if not delta[y:b, x:r].any():
                raise Unreadable("После набора ячейка не изменилась.")
            delta[y:b, x:r] = 0
            if delta.any():
                raise Unreadable("Изменение за пределами выбранной ячейки.")
            cell = cv2.cvtColor(image[y:b, x:r], cv2.COLOR_BGR2GRAY)
            observed = self.planner.numbers.read([cell])[0]
            self.readback.append(observed)
            if observed == edit.value:
                self.index += 1
                self.retried = False
            elif self.retried or observed is None:
                raise Unreadable("Не удалось подтвердить внесённое число.")
            else:
                self.retried = True
                self.corrections += 1
        if self.index == len(self.plan.edits):
            self.phase = "done"
            self.previous = None
            return Command("stop")
        self.previous = image.copy()
        self.phase = "clicked"
        return Command("click", self.plan.edits[self.index])
