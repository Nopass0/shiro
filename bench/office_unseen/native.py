"""Флажки реального окна Win32 для столбцов только что загруженной таблицы.

План выбора строится из изображения и запроса. Проверка по таблице только
отклоняет действие. Чужую точку, подсказку или строку она не возвращает.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from bench.office_choices_native import STYLES
from integrations.office.choices import Choice
from integrations.office.counts import Inspect, name
from integrations.office.digits import Digits
from integrations.office.review import Review

from .readings import RasterReader
from .transport import digest, require

FIELDS = ("Заказы", "Объём", "Сумма")
SPOKEN = ("заказы", "объём", "сумму")


def wants(mask):
    return [key for i, key in enumerate(FIELDS) if mask & (1 << i)]


class Form:
    def __init__(self):
        self.reader = Choice(Path("models"))
        self.reader.address.ocr = RasterReader(self.reader.address.ocr)
        self.chars = Inspect(self.reader, Digits())

    def start(self, mask):
        self.chars.clear()
        command = "Сверь " + " и ".join(
            f for i, f in enumerate(SPOKEN) if mask & (1 << i)
        )
        self.review = Review(self.reader, command)
        self.chars.captions = self.review.captions

    def see(self, frame):
        step = self.review.next(frame)
        observed = self.chars.inspect(frame, "Итоги шт больше 0")
        return step, observed


class Gate:
    def __init__(self, source, mask):
        self.records = {name(k): v for k, v in source.items()}
        self.allowed = {name(k) for k in wants(mask)}
        self.stable = set()
        self.pending = ""
        self.tries = 0
        self.closed = False

    def decide(self, step, visual):
        if self.closed:
            return "closed"
        self.closed = True
        by_name = {name(v.label): v for v in visual}
        if len(visual) != len(self.records) or set(by_name) != self.records.keys():
            return "unreadable"
        if any(
            v.number != self.records[k] or v.confidence < 0.82
            for k, v in by_name.items()
        ):
            return "mismatch"
        seen = {k for k, v in by_name.items() if v.checked}
        if (
            not self.stable <= seen
            or not seen <= self.allowed
            or seen - self.stable not in (set(), {self.pending})
        ):
            return "unexpected"
        if step.state == "done":
            return (
                "done"
                if seen == self.allowed and step.checked == len(seen)
                else "invalid"
            )
        if step.state != "click":
            return "refused"
        label = name(step.label)
        if label not in self.allowed - seen or step.checked != len(seen):
            return "invalid"
        target = by_name[label]
        if (target.x, target.y) != (step.x, step.y):
            return "address"
        if self.pending and self.pending not in seen:
            if label != self.pending or self.tries >= 2:
                return "stalled"
            self.tries += 1
        else:
            self.tries = 1
        self.stable = seen
        self.pending = label
        self.closed = False
        return "retry" if self.tries > 1 else "click"


def labels(table):
    columns = table["columns"]
    mapping = {c["name"].split(",")[0]: c for c in columns}
    require(
        len(mapping) == len(columns) == 6 and all(k in mapping for k in FIELDS),
        "Не удалось выделить показатели",
    )
    return mapping


def initial(frame, send, status):
    """До первой оценки формы ждём две совпадающие отрисовки.

    На новом сеансе Windows в первые кадры попадает запуск отрисовки
    дочерних элементов. Здесь ещё нет предложенной или отправленной точки.
    Любая смена кадра после решения по-прежнему запрещает ввод.
    """
    for index in range(5):
        time.sleep(0.042)
        other = send("refresh")
        if np.array_equal(frame, other):
            status["initial_redraws"] = index
            return other
        frame = other
    raise RuntimeError("Не удалось дождаться устойчивого снимка окна")


def perform(form, send, trace, scene, mask, table, seed, fault, elapsed_ms=None):
    mapping = labels(table)
    numbers = {k: v["present"] for k, v in mapping.items()}
    gate = Gate(numbers, mask)
    form.start(mask)
    rng = random.Random(seed)
    names = list(numbers)
    rng.shuffle(names)
    visible = [str(numbers[k]) for k in names]
    if fault == "damaged":
        i = rng.randrange(len(names))
        visible[i] = str(int(visible[i]) + 1)
    mode = "undo" if fault in ("undo", "drop") else "swap"
    trace["native"] = {"mode": mode, "style": rng.choice(STYLES), "steps": []}
    steps = trace["native"]["steps"]
    frame = send(
        "start",
        names=names,
        counts=visible,
        mode=mode,
        style=trace["native"]["style"],
        seed=seed,
        ledger=True,
    )
    frame = initial(frame, send, trace["native"])
    result = "timeout"
    for i in range(7):
        checkpoint = time.perf_counter()
        step, observed = form.see(frame)
        result = gate.decide(step, observed)
        elapsed = round(1000 * (time.perf_counter() - checkpoint), 3)
        encoded = cv2.imencode(".png", frame)[1].tobytes()
        path = scene / f"form-{i:02}.png"
        with path.open("xb") as f:
            f.write(encoded)
        steps.append(
            {
                "frame": path.name,
                "ms": elapsed_ms() if elapsed_ms else None,
                "sha256": digest(encoded),
                "vision_ms": elapsed,
                "proposal": asdict(step),
                "detected": [asdict(v) for v in observed],
                "state": result,
            }
        )
        if result not in ("click", "retry"):
            break
        again = send("refresh")
        if not np.array_equal(frame, again):
            # Клик по изменённому снимку запрещён. Иногда схема
            # сглаживания текста меняется при инициализации рабочего стола.
            # Ждём две совпадающие отрисовки, затем проверяем заново
            # и подписи, и числа, и состояние каждого чекбокса.
            following = initial(again, send, {})
            pixels = cv2.imencode(".png", following)[1].tobytes()
            newer = scene / f"updated-{i:02}.png"
            with newer.open("xb") as f:
                f.write(pixels)
            steps[-1]["changed"] = {"frame": newer.name, "sha256": digest(pixels)}
            if not equivalent(form, frame, following):
                result = "changed"
                break
            if not np.array_equal(following, send("refresh")):
                result = "unstable"
                break
        frame = send("click", x=step.x, y=step.y)
    actual = send("finish")
    seen = [names[i] for i in actual["selected"]]
    pressed = [names[i] if i is not None else None for i in actual["events"]]
    trace["native"].update(status=result, selected=seen, clicks=pressed)
    require(all(k in wants(mask) for k in pressed), "Постороннее нажатие")
    if result != "done":
        return None
    require(set(seen) == set(wants(mask)), "Окно не подтвердило выбор")
    return sorted(mapping[k]["index"] for k in seen)


def equivalent(form, before, after):
    def describe(frame):
        visual = form.chars.inspect(frame, "Итоги шт больше 0")
        return [
            (name(v.label), v.number, v.x, v.y, v.checked)
            for v in visual
            if v.confidence >= 0.82
        ]

    if before.shape != after.shape:
        return False
    old = describe(before)
    return len(old) == 6 and old == describe(after)
