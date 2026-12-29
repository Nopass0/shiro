"""Ветвления по видимым результатам действий в учебной офисной смене.

На вход поступают только первый текст поручения и кадры. Датчик фокуса
и ранжировщик точек обучены. Проверки целостности и лимиты явные.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .office_focus import Focus, Probe, fingerprint, inset
from .office_scan import OfficeSight
from .quick_ocr import QuickIndex, QuickReader
from .shift import Shift, center, same_line
from .sight import plain, ratio

BUTTONS = {
    "inspect": "Проверить файлы",
    "damaged": "Найти копию",
    "busy": "Повторить восстановление",
    "restored": "Сверить повторно",
    "ready": "Открыть таблицы",
}
BADGES = {
    "inspect": ("Без проверки", "Без проверки"),
    "damaged": ("Проверен", "Не совпадает"),
    "busy": ("Проверен", "Не совпадает"),
    "restored": ("Без проверки", "Без проверки"),
    "ready": ("Проверен", "Проверен"),
}
TRANSITIONS = {
    9: {"inspect": 9},
    10: {"damaged": 10, "ready": 20},
    16: {"busy": 16, "restored": 19},
    17: {"busy": 16, "restored": 19},
    20: {"ready": 20},
}
MAX_RETRIES = 2


def storage_status(nodes):
    """Подпись кнопки и обе строки статуса должны согласоваться."""
    visible = [(n, plain(n.text)) for n in nodes if not n.below and n.conf >= 0.82]
    options = {
        k: [(n, ratio(s, plain(label))) for n, s in visible]
        for k, label in BUTTONS.items()
    }
    hits = {
        k: max(rows, key=lambda item: item[1]) for k, rows in options.items() if rows
    }
    found = [key for key, (_, score) in hits.items() if score >= 0.93]
    if len(found) != 1:
        return None
    key = found[0]
    button = hits[key][0]
    possible = {plain(v): v for pair in BADGES.values() for v in pair}
    rows = sorted(
        ((node, possible[s]) for node, s in visible if s in possible),
        key=lambda pair: center(pair[0]),
    )
    if len(rows) != 2 or tuple(name for _, name in rows) != BADGES[key]:
        return None
    first, second = rows[0][0], rows[1][0]
    if same_line(first, second) or abs(first.x - second.x) > 20 or second.b >= button.y:
        return None
    return key, button


def field_preview(image, probe, readers):
    """Только однострочные значения без кавычек. Оба чтения с текущих пикселей."""
    import cv2

    gray = cv2.cvtColor(inset(image, probe.box, probe.search), cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect((gray < 215).astype("uint8"))
    if not w or not h:
        return []
    box = (
        max(0, x - 2),
        max(0, y - 2),
        min(gray.shape[1], x + w + 2),
        min(gray.shape[0], y + h + 2),
    )
    return [reader.read(gray, [box])[0] for reader in readers]


def selection_seen(image, previous, probe):
    """Выделение должно появиться внутри текущего поля, на месте числа."""
    import cv2

    current = inset(image, probe.box, probe.search)
    change = cv2.absdiff(current, previous).max(axis=2) > 48
    count = int(np.count_nonzero(change))
    active = np.ptp(current, axis=2) > 55
    old_ink = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY) < 170
    return bool(
        count > 60
        and np.count_nonzero(active & change) > count / 3
        and np.count_nonzero(old_ink & change) >= 0.7 * np.count_nonzero(old_ink)
    )


class AdaptiveShift(Shift):
    def __init__(self, root=Path("models"), *, quick=True, grouped=True, **kwargs):
        root = Path(root)
        if grouped and "sight" not in kwargs:
            kwargs["sight"] = OfficeSight(root)
        if not kwargs.get("crosscheck", True):
            raise ValueError("Для обратной связи нужны два независимых чтения.")
        super().__init__(root, **kwargs)
        self.focus = Focus(root)
        if quick:
            self.sight.index = QuickIndex(
                QuickReader(root / "display.onnx", punctuation=False),
                limit=310,
                history=8,
            )

    def __call__(self, png, request=None, *, clarification=""):
        if isinstance(self.sight, OfficeSight):
            self.sight.field_only = (
                request is None
                and self.stage < self.end
                and self.ops[self.stage][0] == "type"
            )
        return super().__call__(png, request, clarification=clarification)

    def reset(self):
        super().reset()
        self.probe = None
        self.pending = ""
        self.began = None
        self.selected = None
        self.observed = Counter()
        self.retried = False
        self.corrected = False
        self.refocused = False

    def stop(self, reason):
        self.probe = self.began = self.selected = None
        self.pending = ""
        return super().stop(reason)

    def before_input(self, image):
        p = self.probe
        if p is None or image.shape != p.shape:
            return self.stop("unknown input target")
        if fingerprint(image) == p.before and not self.refocused:
            self.observed["focus_retry"] += 1
            self.refocused = True
            x, y = p.point
            return {"action": "click", "x": x, "y": y}
        if not self.focus.confirmed(p, image) or p.change(image) > 6:
            return self.stop("unconfirmed input focus")
        self.observed["focus"] += 1
        self.pending = self.ops[self.stage][1]
        self.began = fingerprint(image)
        return super().one(image)

    def after_input(self, image):
        p = self.probe
        if not self.focus.confirmed(p, image):
            return self.stop("focus lost after input")
        key = self.pending
        text = self.vars[key]
        if self.selected is not None:
            if not selection_seen(image, self.selected, p):
                return self.stop("selection not visible")
            self.corrected = True
            self.selected = None
            self.observed["correction"] += 1
            return {"action": "type", "text": text}
        if p.change(image) < 20:
            if self.retried or self.corrected or fingerprint(image) != self.began:
                return self.stop("input not confirmed")
            self.observed["type_retry"] += 1
            self.retried = True
            return {"action": "type", "text": text}
        if key in ("project", "amount", "leader"):
            readings = field_preview(image, p, (self.sight.index.reader, self.reader))
            valid = [word for word, conf in readings if conf >= 0.90]
            if not any(
                (word == text if key == "amount" else plain(word) == plain(text))
                for word in valid
            ):
                if (
                    key == "amount"
                    and not self.corrected
                    and len(valid) == 2
                    and valid[0] == valid[1]
                    and valid[0].isdecimal()
                    and abs(len(valid[0]) - len(text)) <= 1
                ):
                    self.selected = inset(image, p.box, p.search).copy()
                    self.observed["wrong_amount"] += 1
                    return {"action": "key", "key": "Control+a"}
                return self.stop("typed field mismatch")
            self.observed["read_back"] += 1
        self.observed["input_changed"] += 1
        self.pending = ""
        self.probe = self.began = None
        return None

    def storage(self, image):
        seen = storage_status(self.nodes)
        if seen is None:
            return self.stop("ambiguous storage screen")
        state, target = seen
        next_stage = TRANSITIONS[self.stage].get(state)
        if next_stage is None:
            return self.stop("unexpected storage screen")
        self.observed[state] += 1
        if state == "busy" and self.observed[state] > MAX_RETRIES:
            return self.stop("storage still busy")
        if self.stage == 10 and state == "ready":
            self.observed["clean"] += 1
        self.stage = min(next_stage, self.end)
        event = super().one(image)
        if event["action"] == "click" and not (
            target.x - 8 <= event["x"] <= target.r + 8
            and target.y - 8 <= event["y"] <= target.b + 8
        ):
            return self.stop("storage action disagrees with label")
        return event

    def one(self, image):
        if self.pending:
            action = self.after_input(image)
            if action is not None:
                return action
        if self.ops[self.stage][0] == "type":
            return self.before_input(image)
        if self.stage in TRANSITIONS:
            return self.storage(image)
        action = super().one(image)
        if (
            action["action"] == "click"
            and self.stage < self.end
            and self.ops[self.stage][0] == "type"
        ):
            self.probe = Probe.at(
                image,
                action,
                search=self.ops[self.stage][1] == "project",
                regions=getattr(self.sight, "regions", None),
            )
            self.retried = self.corrected = self.refocused = False
            if self.probe is None:
                return self.stop("no visible empty field")
        return action
