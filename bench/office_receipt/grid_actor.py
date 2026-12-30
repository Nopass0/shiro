"""Действия определяются только по двум строкам задания и пикселям."""

from __future__ import annotations

from dataclasses import dataclass

import cv2

from bench.office_unseen.actor import Vision, key
from integrations.office.receipt_grid import caption_matches, match_key, ticket
from integrations.office.receipt_scan import Reader, components


@dataclass(frozen=True)
class Request:
    label: str
    code: str


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    point: tuple[int, int] | None = None
    cents: int | None = None
    unit: str = ""
    bounds: tuple | None = None


class Operator:
    """Не имеет доступа к странице, HTML, браузеру, правильной сумме или файлу."""

    def __init__(self, request: Request, reader: Reader):
        self.request = request
        self.reader = reader
        self.vision = Vision(reader.caption)
        self.prior = None
        self.detail = False
        self.tried = False

    def cell(self, pixels):
        result, _, bounds = self.reader.observation(
            pixels,
            self.request.label,
            code=self.request.code,
        )
        if (
            result.reason != "read"
            or bounds is None
            or result.amount is None
            or not result.unit
        ):
            return Decision("stop", result.reason)
        if self.prior and self.prior != (result.amount, result.unit):
            return Decision("stop", "changed_sheet")
        x1, y1, x2, y2 = bounds
        return Decision(
            "open",
            "row_and_column",
            (round((x1 + x2) * 0.5), round((y1 + y2) * 0.5)),
            result.amount,
            result.unit,
            bounds,
        )

    def card_number(self, gray):
        boxes = components(gray)
        if not 4 <= len(boxes) <= 30:
            return False
        items = self.reader.caption._read(gray, boxes, lambda: False, height=21)
        picks = [(b, t) for b, t in zip(boxes, items, strict=True) if ticket(t[0])]
        headers = [
            (b, t)
            for b, t in zip(boxes, items, strict=True)
            if key(t[0]) == key("Заявка")
        ]
        if len(picks) != 1 or len(headers) != 1:
            return False
        box, first = picks[0]
        heading, value = headers[0]
        h = box[3] - box[1]
        if not (
            0 <= box[1] - heading[3] < 3 * h and abs(box[0] - heading[0]) < 0.7 * h
        ):
            return False
        verify = self.reader.table._read(gray, [heading], lambda: False, height=22)[0]
        if not all(
            caption_matches(s, "Заявка") and p >= 0.91 for s, p in (value, verify)
        ):
            return False
        return first[0] == self.request.code and match_key(
            gray, box, self.request.code, self.reader, first
        )

    def button(self, pixels, label):
        # Два разных набора весов. Не выбирать первую кнопку среди повторов.
        found = []
        for net in (self.reader.caption, self.reader.table):
            self.vision.reader = net
            candidates = self.vision.scan(pixels)
            pairs = [item for item in candidates if key(item.text) == key(label)]
            if len(pairs) != 1:
                return None
            item = pairs[0]
            if item.score < 0.91 or not caption_matches(item.text, label):
                return None
            found.append((item.x, item.y))
        return found[0] if len(set(found)) == 1 else None

    def card(self, pixels):
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        if not self.card_number(gray):
            return Decision("stop", "unknown_card")
        result, _, bounds = self.reader.observation(pixels, self.request.label)
        if result.reason != "read" or result.amount is None or not result.unit:
            return Decision("stop", result.reason)
        # Не переносить на карточку проверку одноимённого процента или
        # другого столбца, даже если числовое значение совпало.
        if not result.label or not all(
            caption_matches(s, self.request.label) and p >= 0.88
            for model, h in ((self.reader.caption, 21), (self.reader.table, 22))
            for s, p in model._read(gray, [result.label], lambda: False, height=h)
        ):
            return Decision("stop", "wrong_heading")
        agrees = (result.amount, result.unit) == self.prior
        if not agrees and self.tried:
            return Decision(
                "stop", "persistent", None, result.amount, result.unit, bounds
            )
        point = self.button(pixels, "Скачать" if agrees else "Назад")
        if not point:
            return Decision(
                "stop", "unsafe_button", None, result.amount, result.unit, bounds
            )
        return Decision(
            "export" if agrees else "back",
            "equal" if agrees else "mismatch",
            point,
            result.amount,
            result.unit,
            bounds,
        )

    def decide(self, pixels):
        return self.card(pixels) if self.detail else self.cell(pixels)

    def clicked(self, d):
        if d.action == "open":
            self.detail = True
            self.prior = (d.cents, d.unit)
        elif d.action == "back":
            self.detail = False
            self.tried = True
