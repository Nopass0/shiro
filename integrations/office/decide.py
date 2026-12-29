"""Выбор следующего действия только в закрытой учебной панели клиента.

На входе каждый раз PNG активного учебного окна и одни и те же токены
цели. Нет дерева интерфейса, имён файлов, номера шага или эталонного
следующего действия. Транспорт и ограничения действий проверяет Rust.
"""

import base64
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from shira.window_address import WindowAddress, _reading_box, equivalent

ACTIONS = (
    "Готово",
    "Открыть сводку",
    "Вернуться к выбору",
    "Заказов",
    "Объём",
    "Сумма, ₽",
    "Сохранить новый XLSX",
    "Подготовить письмо",
    "Сохранить черновик EML",
    "Воздержаться",
)
FIELDS = ACTIONS[3:6]
REFUSE = len(ACTIONS) - 1
STEPS = ("table", "report", "book", "letter", "saved")
SEEN = ("Учебный EML", "Без отправки", "Отправить", "Показать папку")
CHECKS = (*FIELDS, "В письмо только расхождения", "Включить весь обработанный лист")
MODEL = Path("models/office_decide.npz")
EMPTY = (None,) * len(ACTIONS)
# Битовая маска полей, просмотр документа, нужен черновик.
Goal = tuple[int, bool, bool]


def bits(mask):
    return tuple(bool(mask & (1 << i)) for i in range(3))


@dataclass(frozen=True)
class Observation:
    page: str
    selected: int = 0
    points: tuple = EMPTY

    def tokens(self, goal: Goal, read: bool):
        want, inspect, mail = goal
        return np.float32(
            [
                *(self.page == value for value in STEPS),
                *bits(self.selected),
                *bits(want),
                inspect,
                mail,
                read,
            ]
        )


def buttons(image, gray, reader):
    # Три активных фона кнопок текущей темы клиента. Положение не задаётся.
    boxes = []
    for color in ((35, 45, 66), (101, 223, 194), (28, 61, 64)):
        plane = cv2.inRange(image, color[::-1], color[::-1])
        for x, y, w, h, area in cv2.connectedComponentsWithStats(plane)[2][1:].tolist():
            if 82 < w < 320 and 24 < h < 50 and area > w * h * 0.65:
                boxes.append((x + 4, y + 4, x + w - 4, y + h - 4))
    if not 1 <= len(boxes) <= 32:
        return {}
    values = reader.ocr.read_all(gray, boxes, lambda: False)
    found = {}
    labels = (*ACTIONS[1:3], *ACTIONS[6:9], *SEEN)
    for (x, y, r, b), (name, score) in zip(boxes, values, strict=True):
        for title in labels:
            if score >= 0.91 and equivalent(name, title):
                if title in found:
                    return {}
                found[title] = ((x + r) // 2, (y + b) // 2)
    return found


def remove_highlight(bgr):
    # Лишь пульсирующая цветная рамка вокруг флажка, сам знак серый.
    mask = cv2.inRange(bgr, (102, 128, 50), (201, 235, 134))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if 19 <= w <= 32 and abs(h - w) <= 2 and min(x, y) > 2:
            center = bgr[y - 2 : y + h + 2, x - 2 : x + w + 2]
            yy, xx = np.indices(center.shape[:2])
            pixels = (np.hypot(yy - (h + 3) / 2, xx - (w + 3) / 2) > 8.7) & (
                center[:, :, 1] > center[:, :, 2] * 1.22
            )
            center[pixels] = [52, 33, 25]


def checks(image, reader):
    ink = image.copy()
    remove_highlight(ink)
    gray = cv2.cvtColor(ink, cv2.COLOR_BGR2GRAY)
    marks = [
        m
        for m in reader.box.detect(gray)
        if m.kind == "check" and m.checked is not None
    ]
    if not 1 <= len(marks) <= 8:
        return {}
    regions = []
    for m in marks:
        box = _reading_box(gray, m, ink)
        if box is None:
            return {}
        regions.append(box)
    first = reader.ocr.read_all(gray, regions, lambda: False)
    found = {}
    for m, region, (word, conf) in zip(marks, regions, first, strict=True):
        if not word or conf < 0.85:
            # Помимо окна по контуру читаем разные масштабы без снятия
            # требований к единице. Пропуск или конфликт ведут к отказу.
            readings = [
                reader.ocr._read(gray, [region], lambda: False, height=h)[0]
                for h in (17, 19, 23, 25)
            ]
            votes = [s for s, c in readings if c >= 0.85]
            choices = [s for s in set(votes) if votes.count(s) >= 3]
            if len(choices) != 1:
                return {}
            word = choices[0]
        possible = [s for s in CHECKS if equivalent(word, s)]
        if len(possible) != 1 or possible[0] in found:
            return {}
        found[possible[0]] = (m.centre, bool(m.checked))
    return found


def headings(image, reader):
    # Текст статуса в едином цвете акцента. Рамки и заливка кнопок
    # отфильтровываются по габаритам без таблицы положений.
    plane = cv2.inRange(image, (149, 166, 40), (222, 241, 139))
    regions = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(
        cv2.dilate(plane, np.ones((2, 10), np.uint8))
    )[2][1:].tolist():
        if 33 <= w <= 375 and 8 <= h <= 29:
            regions.append((x, y - 2, x + w, y + h + 2))
    if len(regions) > 32:
        return []
    readings = reader.ocr.read_all(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), regions, lambda: False
    )
    return [s for s, c in readings if c >= 0.86]


def local_checks(image, reader, keys):
    # Распознав таблицу, находим контуры широких карточек и читаем левую
    # зону названий. Размер и положение определяются на свежем снимке.
    boxes = "Учебный EML" in keys
    if not boxes and "Без отправки" not in keys:
        return {}
    plane = cv2.inRange(image, (52, 33, 25), (52, 33, 25))
    regions = [
        (x, y, w, h)
        for x, y, w, h, n in cv2.connectedComponentsWithStats(plane)[2][1:].tolist()
        if w > image.shape[1] // 2
        and n > w * h * 0.28
        and (30 < h < 70 if boxes else h > 250)
    ]
    if len(regions) != (3 if boxes else 1):
        return checks(image, reader)
    left = max(0, min(x for x, _, _, _ in regions) - 8)
    y0 = max(0, min(y for _, y, _, _ in regions) - 8)
    right = max(x + w for x, _, w, _ in regions)
    # Флажок параметра письма под основной таблицей также должен быть виден.
    bottom = image.shape[0] if boxes else max(y + h for _, y, _, h in regions)
    frame = image[y0:bottom, left : left + (right - left) // 2]
    found = checks(frame, reader)
    return {
        name: ((x + left, y + y0), value) for name, ((x, y), value) in found.items()
    }


def see(image, reader, *, full=False):
    if image is None or image.shape != (870, 1120, 3):
        raise ValueError("shape")
    keys = buttons(image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), reader)
    fields = checks(image, reader) if full else local_checks(image, reader, keys)
    heads = headings(image, reader) if full else None
    points = [None] * len(ACTIONS)
    for i, name in enumerate(ACTIONS):
        if name in keys:
            points[i] = keys[name]
        if name in fields:
            points[i] = fields[name][0]
    active = {i for i, p in enumerate(points) if p}
    point = tuple(points)
    if "Отправить" in keys:
        raise ValueError("dispatch")
    if (
        active == {1, 3, 4, 5, 6}
        and "Учебный EML" in keys
        and set(fields) == set(CHECKS[:4])
        and not fields[CHECKS[3]][1]
    ):
        chosen = sum(1 << j for j, s in enumerate(FIELDS) if fields[s][1])
        return Observation("table", chosen, point)
    if active == {2} and not fields:
        return Observation("report", 0, point)
    if active == {7} and not fields and "Показать папку" in keys:
        return Observation("book", 0, point)
    if (
        active == {8}
        and "Без отправки" in keys
        and set(fields) == {CHECKS[4]}
        and not fields[CHECKS[4]][1]
    ):
        return Observation("letter", 0, point)
    if (
        not active
        and not fields
        and "Показать папку" in keys
        and any(
            equivalent(h, "Книга и черновик проверены")
            for h in (heads if full else headings(image, reader))
        )
    ):
        return Observation("saved")
    raise ValueError("incomplete")


def affine(x, values, name):
    return x @ values[name + ".weight"].T + values[name + ".bias"]


def head(x, values, prefix):
    layer = np.tanh(affine(x, values, prefix + ".0"))
    return affine(layer, values, prefix + ".2")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def choose(obs, goal, read, values):
    # Та же сеть, что в обучении, без PyTorch.
    row = obs.tokens(goal, read)
    local = sigmoid(head(np.stack((row[5:8], row[8:11]), -1), values, "item")[:, 0])
    joined = np.r_[row[:5], row[11:], local.sum(), row[5:8].sum()]
    z = head(joined, values, "global_head")
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    level = int(probs.argmax())
    score = float(probs[level])
    if not 0.98 <= score <= 1 or not np.isfinite(local).all():
        return REFUSE, 0.0
    if level != 3:
        return level if level <= 2 else level + 2, score
    choices = [i for i in range(3) if local[i] > 0.95 and obs.selected ^ (1 << i)]
    if not choices or np.any((local >= 0.05) & (local <= 0.95)):
        return REFUSE, 0.0
    field = max(choices, key=lambda i: local[i])
    return field + 3, min(score, float(local[field]))


def load_model(path=MODEL):
    with np.load(path, allow_pickle=False) as f:
        values = dict(f.items())
    if sum(x.size for x in values.values()) != 497:
        raise ValueError("adapter")
    return values


def parse_goal(value):
    if (
        not isinstance(value, list)
        or len(value) != 3
        or type(value[0]) is not int
        or not 1 <= value[0] <= 7
        or any(type(flag) is not bool for flag in value[1:])
    ):
        raise ValueError("goal")
    return tuple(value)


class Controller:
    def __init__(self):
        self.reader = WindowAddress()
        self.values = load_model()
        self.read = False
        self.goal = None
        self.frames = set()
        self.last_check = None
        self.retried = False

    def decision(self, png, goal, *, retry_check=False):
        start = perf_counter()
        if (
            not png.startswith(b"\x89PNG\r\n\x1a\n")
            or png[16:24] != b"\x00\x00\x04\x60\x00\x00\x03\x66"
        ):
            raise ValueError("shape")
        digest = hashlib.sha256(png).hexdigest()
        previous = self.last_check
        self.last_check = None
        if retry_check:
            if self.retried or previous is None:
                raise ValueError("repeat")
            self.retried = True
        if (
            len(self.frames) >= 16
            or ((digest, self.read) in self.frames and not retry_check)
            or (self.goal is not None and self.goal != goal)
        ):
            raise ValueError("repeat")
        # Закрытие просмотренного документа иногда возвращает исходный
        # снимок пиксель в пиксель. Учитывается и факт просмотра.
        self.frames.add((digest, self.read))
        self.goal = goal
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        obs = see(image, self.reader)
        read = self.read or obs.page == "report"
        predict = perf_counter()
        move, score = choose(obs, goal, read, self.values)
        end = perf_counter()
        point = obs.points[move]
        if move == REFUSE or move != 0 and point is None:
            raise ValueError("refusal")
        # Повторная оценка нового кадра. Один повтор допустим только для
        # той же отметки, если наблюдаемое состояние не изменилось.
        if 3 <= move <= 5 and obs.page == "table":
            self.last_check = (move, obs.selected, read)
        if retry_check and previous != self.last_check:
            raise ValueError("repeat")
        self.read = read
        return {
            "frame": digest,
            "action": move,
            "score": round(score, 6),
            "page": obs.page,
            "selected": obs.selected,
            "point": point,
            "read": read,
            "vision_ms": round(1000 * (predict - start), 3),
            "predict_us": round(1e6 * (end - predict), 3),
        }


def pipe(src, dst):
    controller = Controller()
    for _ in range(16):
        line = src.readline(1_600_000)
        if not line:
            return
        try:
            if not line.endswith(b"\n"):
                raise ValueError("size")
            req = json.loads(line)
            if not isinstance(req, dict) or not (
                set(req) == {"goal", "png"}
                or set(req) == {"goal", "png", "retry_check"}
                and req["retry_check"] is True
            ):
                raise ValueError("request")
            raw = base64.b64decode(req["png"], validate=True)
            answer = controller.decision(
                raw, parse_goal(req["goal"]), retry_check=req.get("retry_check", False)
            )
        except (ValueError, TypeError, UnicodeError, cv2.error):
            print('{"error":"refused"}', file=dst, flush=True)
            return
        print(json.dumps(answer), file=dst, flush=True)
        if answer["action"] == 0:
            return


def no_external_calls(event, _args):
    # Второй барьер внутри отдельного процесса. Он не применяется к
    # браузеру и проверяется отдельно от адресации сообщений Win32.
    if event.startswith(("socket.", "smtplib.")) or event in {
        "subprocess.Popen",
        "os.system",
        "os.startfile",
        "os.exec",
        "os.spawn",
    }:
        raise PermissionError("Процесс принятия решений работает только с каналом.")


if __name__ == "__main__":
    sys.addaudithook(no_external_calls)
    pipe(sys.stdin.buffer, sys.stdout)
