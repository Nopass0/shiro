"""Local point previews for amounts, labels and controls on one printed form.

All state is scoped to one request. Inputs are pixels and a list of role-label
pairs. Neither a reference image nor application-specific metadata is required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check, detailed_lines
from .read_target import Word
from .window_address import KINDS, AddressHit, WindowAddress, _reading_box, equivalent
from .window_control import ControlScorer
from .window_features import Frame
from .window_point import Scorer
from .window_select import SelectScorer, score
from .window_text import Cue

AMOUNT = re.compile(
    r"([+-]?)([0-9]+|[0-9]{1,3}(?: [0-9]{3})+)[.,]([0-9]{2})\s*([₽$€]?)"
)


def amount(s):
    match = AMOUNT.fullmatch(" ".join(s.split()))
    if not match:
        return None
    sign, big, small, unit = match.groups()
    return (sign, big.replace(" ", ""), small, unit)


def normalize(gray):
    """Suppress a slow illumination gradient and strengthen fine border ink."""
    h, w = gray.shape
    if gray[::11, ::11].mean() < 112:
        return 255 - gray
    sample = cv2.resize(
        gray, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA
    )
    brush = np.ones((5, 5), np.uint8)
    light = cv2.morphologyEx(sample, cv2.MORPH_CLOSE, brush)
    surface = cv2.resize(cv2.GaussianBlur(light, (5, 5), 1.1), (w, h))
    plain = cv2.divide(gray, surface, scale=246)
    return cv2.addWeighted(plain, 1.65, cv2.GaussianBlur(plain, (5, 5), 1), -0.65, 0)


def surrounds(gray):
    """Recover three-sided Win32 bevels after perspective rectification.

    These can be missing a whole side or a lower rule on a clipped white
    field. Keep a wide horizontal rule with one perpendicular dark return.
    Reject rows of letters and the opposite-facing bevel of a raised button.
    """
    height, width = gray.shape
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    mask = cv2.compare(dark, 21, cv2.CMP_GT)
    outlines = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    inputs, buttons, choices = [], [], []
    for shape in outlines:
        x, y, w, h = cv2.boundingRect(shape)
        if (
            not 11 <= h <= 72
            or w < 2 * h
            or min(x, y) < 3
            or x + w + 2 >= width
            or y + h + 2 >= height
        ):
            continue
        a = mask[y : y + h, x : x + w]
        top = np.mean(a[:5].max(0) > 0)
        left = np.mean(a[:, :5].max(1) > 0)
        bot = np.mean(a[-4:].max(0) > 0)
        right = np.mean(a[:, -4:].max(1) > 0)
        bg = gray[y + 4 : y + h - 3, x + 5 : x + w - 6]
        avg, std = cv2.meanStdDev(bg)
        value, noise = avg[0, 0], std[0, 0]
        box = (x / width, y / height, (x + w) / width, (y + h) / height)
        if min(bot, right) > 0.74 and max(top, left) < 0.3:
            buttons.append(box)
        elif min(top, left) > 0.65 and w > 2.6 * h:
            if (
                value > 145
                and noise < 16
                and ((bot < 0.45 and right < 0.55) or min(bot, right) > 0.7)
            ):
                inputs.append(box)
            elif noise >= 10 and right > 0.45:
                choices.append(box)
        if len(inputs) + len(buttons) + len(choices) > 128:
            return [], [], []
    distinct = []
    for box in inputs:
        if not any(
            max(
                abs(a - b) * size
                for a, b, size in zip(
                    box, old, (width, height, width, height), strict=True
                )
            )
            <= 4
            for old in distinct
        ):
            distinct.append(box)
    return distinct, buttons, choices


def inside(point, box, size):
    x, y = point
    l, t, r, b = box
    w, h = size
    return l * w <= x < r * w and t * h <= y < b * h


def selected(point, box, confidence, text, checked=None):
    return AddressHit(
        tuple(map(int, point)), tuple(map(float, box)), float(confidence), text, checked
    )


def _captions(ocr, gray, cancel):
    """One read per crop, omitting fragments already contained in another."""
    h, w = gray.shape
    boxes = detailed_lines(gray, 351)
    if len(boxes) > 350:
        return None
    if not boxes:
        return []
    source = np.int32(boxes)
    x, y, r, b = source.T
    width, height = r - x, b - y
    common = np.maximum(0, np.minimum(r[:, None], r) - np.maximum(x[:, None], x))
    across = np.maximum(0, np.minimum(b[:, None], b) - np.maximum(y[:, None], y))
    inside = (common >= 0.97 * width[:, None]) & (across >= 0.88 * height[:, None])
    similar = (height <= 1.05 * height[:, None]) & (height > 0.8 * height[:, None])
    larger = (width > width[:, None]) & (width <= 1.65 * width[:, None])
    keep = ~(inside & similar & larger).any(axis=1)
    regions = [box for box, ok in zip(boxes, keep, strict=True) if ok]
    outputs = ocr.read_all(gray, regions, cancel)
    return [
        (x / w, y / h, r / w, b / h, text, conf)
        for (x, y, r, b), (text, conf) in zip(regions, outputs, strict=True)
        if text and conf > 0.53
    ]


def _readings(frame, labels):
    return [
        selected(frame.points[i], frame.boxes[i], row[5], row[4])
        for i, row in enumerate(labels)
    ]


def _unique(candidates):
    if not candidates:
        return None
    best = max(candidates, key=lambda z: z.confidence)
    x, y = best.point
    if any(max(abs(x - a.point[0]), abs(y - a.point[1])) > 11 for a in candidates):
        return None
    return best


def _seen(rows, label, kind):
    if kind == "amount":
        target = amount(label)
        return [a for a in rows if amount(a.text) == target] if target else []
    return [a for a in rows if equivalent(a.text, label)]


def _colon_end(patch):
    """Two vertically aligned dots after a field label are typography."""
    h, w = patch.shape
    if not 12 <= h <= 60 or w < h:
        return None
    cut = max(0, w - h)
    right = patch[:, cut:]
    median = float(np.median(right))
    ink = cv2.compare(cv2.absdiff(right, median), 55, cv2.CMP_GT)
    dots = [
        (int(x), int(y), int(a), int(b))
        for x, y, a, b, d in cv2.connectedComponentsWithStats(ink)[2][1:]
        if x + a >= ink.shape[1] - h * 0.45 and max(a, b) < h * 0.24 and d >= 2
    ]
    for x, y, a, b in dots:
        for u, v, c, d in dots:
            if (
                abs(x + 0.5 * a - u - 0.5 * c) > max(1, h * 0.065)
                or not 0.2 * h <= v - y <= 0.58 * h
            ):
                continue
            if y < h * 0.12 or v + d > h * 0.88:
                continue
            begin = min(x, u)
            if (
                begin < 1
                or ink[:, begin - 1].any()
                or ink[:, max(x + a, u + c) :].any()
            ):
                continue
            return cut + begin
    return None


def field_captions(ocr, gray, labels, cancel):
    """Read captions with their terminal colon removed, before matching."""
    h, w = gray.shape
    ids, boxes = [], []
    for i, (l, t, r, b, text, _) in enumerate(labels):
        if not any(c.isalpha() for c in text):
            continue
        x, y, u, v = np.rint(np.array([l, t, r, b]) * [w, h, w, h]).astype(int)
        end = _colon_end(gray[y:v, x:u])
        if end:
            ids.append(i)
            boxes.append((x, y, x + end, v))
    if not ids:
        return labels
    if len(ids) > 64:
        return []
    outputs = ocr.labels(gray, boxes, cancel)
    labels = list(labels)
    for i, (text, conf) in zip(ids, outputs, strict=True):
        if text and conf >= 0.78:
            labels[i] = (*labels[i][:4], text, conf)
    return labels


def whole_values(rows):
    """Keep only full amounts, even when OCR split on a thousands separator."""
    values = [(i, a) for i, row in enumerate(rows) if (a := amount(row[4]))]
    if not values:
        return rows
    if len(values) > 128:
        return []
    ignore = set()
    for i, first in values:
        l, t, r, b = rows[i][:4]
        for j, other in values:
            if i == j or first == other:
                continue
            x, y, u, v = rows[j][:4]
            if min(b, v) - max(y, t) < 0.7 * (b - t) or min(r, u) - max(l, x) < 0.78 * (
                r - l
            ):
                continue
            if u - x > 1.08 * (r - l) or (
                u - x > 0.93 * (r - l)
                and (
                    len(other[1]) >= len(first[1])
                    or any(other[k] and not first[k] for k in (0, 3))
                )
            ):
                ignore.add(i)
    return [row for i, row in enumerate(rows) if i not in ignore]


def confirmed_values(ocr, gray, labels, cancel):
    """Re-read short numeric crops before indexing them, independent of requests."""
    h, w = gray.shape
    ids = [
        i
        for i, row in enumerate(labels)
        if any(c.isdecimal() for c in row[4]) and len(row[4]) <= 24
    ]
    if not ids:
        return labels
    if len(ids) > 128:
        return []
    boxes = [
        tuple(np.rint(np.array(labels[i][:4]) * [w, h, w, h]).astype(int)) for i in ids
    ]
    low, mid = (ocr._read(gray, boxes, cancel, height=h) for h in (17, 19))
    # Only spend two more passes on ambiguous monetary readings. A decimal
    # separator with no valid parse can be due to a digit read as currency.
    weak = [
        j
        for j, i in enumerate(ids)
        if any(c in labels[i][4] for c in ",.₽$€%")
        and (
            not amount(labels[i][4])
            or amount(labels[i][4]) != amount(low[j][0])
            or amount(labels[i][4]) != amount(mid[j][0])
        )
    ]
    extra = {}
    if weak:
        views = [
            ocr._read(gray, [boxes[j] for j in weak], cancel, height=h)
            for h in (24, 28)
        ]
        extra = {j: [v[k] for v in views] for k, j in enumerate(weak)}
    labels = list(labels)
    for j, i in enumerate(ids):
        old = labels[i]
        readings = [old[4:], low[j], mid[j]] + extra.get(j, [])
        readings = [(t, p) for t, p in readings if t and p >= 0.80]
        parsed = [(a, t, p) for t, p in readings if (a := amount(t))]
        if parsed:
            # A leading digit may be suppressed at larger sampling heights.
            # Never use a suffix in place of a plausible full reading.
            longest = max(len(a[1]) for a, _, _ in parsed)
            full = [z for z in parsed if len(z[0][1]) == longest]
            counts = {
                value: sum(a == value for a, _, _ in full) for value, _, _ in full
            }
            value, text, confidence = max(full, key=lambda z: (counts[z[0]], z[2]))
            other_count = max([v for k, v in counts.items() if k != value], default=0)
            protected = any(
                (a[0] and not value[0]) or (a[3] and not value[3]) for a, _, _ in parsed
            )
            if counts[value] >= 2 and counts[value] > other_count and not protected:
                labels[i] = (*old[:4], text, confidence)
            elif amount(old[4]):
                labels[i] = (*old[:4], "", 0.0)
        elif readings:
            text, confidence = max(
                readings, key=lambda z: (sum(t == z[0] for t, _ in readings), z[1])
            )
            if sum(t == text for t, _ in readings) >= 2:
                labels[i] = (*old[:4], text, confidence)
    return whole_values([row for row in labels if row[4]])


def adjacent_tokens(rows, width, height):
    """Join a short word to an adjacent identifier split at a space.

    Build these proposals only from complete, individually confident runs
    on one baseline. Restrict them to ordinary text, never monetary amounts.
    """
    starts = [row for row in rows if row[4].isalpha() and row[5] >= 0.88]
    ends = [
        row
        for row in rows
        if re.fullmatch(r"[0-9]+(?:[-/][A-Za-zА-Яа-я0-9]+)?", row[4]) and row[5] >= 0.88
    ]
    if len(starts) * len(ends) > 4096:
        return []
    pairs = []
    for l, t, r, b, s, p in starts:
        for x, y, u, v, n, q in ends:
            size = max(v - y, b - t)
            if abs(t + b - y - v) > 0.4 * size or min(v - y, b - t) < 0.58 * size:
                continue
            if not -0.1 * size * height <= (x - r) * width <= 0.48 * size * height:
                continue
            pairs.append((l, min(t, y), u, max(b, v), s + " " + n, min(p, q)))
    return pairs if len(pairs) <= 64 else []


def mark_captions(ocr, gray, boxes, cancel):
    """Read compact controls at multiple heights, independently of queries."""
    main = ocr.read_all(gray, boxes, cancel)
    if not 1 <= len(boxes) <= 48:
        return main
    # A character can disappear when the stride coincides with a downstroke.
    coarse = ocr._read(gray, boxes, cancel, height=18)
    fine = ocr._read(gray, boxes, cancel, height=27)
    ids = [
        i
        for i, s in enumerate(main)
        if s[0] != coarse[i][0]
        or s[0] != fine[i][0]
        or (not s[0].isascii() and len(s[0]) >= 10)
    ]
    if not ids:
        return main
    selected = [boxes[i] for i in ids]
    variants = [ocr._read(gray, selected, cancel, height=h) for h in (24, 28)]
    # A Cyrillic caption without spaces can contain a confusable digit.
    # Confirm the all-letter reading twice, only for identical visual shapes.
    maybe = [
        j
        for j, i in enumerate(ids)
        if any(
            re.fullmatch(r"[а-я]{5,}[0-9]", t) for t, p in (main[i], coarse[i], fine[i])
        )
    ]
    extra = {}
    if maybe:
        more = [
            ocr._read(gray, [selected[j] for j in maybe], cancel, height=h)
            for h in (15, 20)
        ]
        extra = {j: [v[k] for v in more] for k, j in enumerate(maybe)}
    for j, i in enumerate(ids):
        options = [main[i], coarse[i], fine[i]] + [read[j] for read in variants]
        known = [(text, p) for text, p in options if text and p >= 0.78]
        if not known:
            continue
        counts = {text: sum(t == text for t, _ in known) for text, _ in known}
        best = max(known, key=lambda pair: (counts[pair[0]], pair[1]))
        if counts[best[0]] >= 2:
            main[i] = best
        if j in extra:
            seen = Word.parse(main[i][0]).look
            alpha = [
                (s, p)
                for s, p in known + extra[j]
                if p > 0.9 and s.isalpha() and Word.parse(s).look == seen
            ]
            if len(alpha) >= 2 and len({s for s, _ in alpha}) == 1:
                main[i] = max(alpha, key=lambda pair: pair[1])
    return main


def possible_duplicate(frame, unique, expected):
    """Refuse a second, nearly identical line with uncertain letters."""
    if expected.digit or len(expected.look) < 8:
        return False
    x, y = unique.point
    for i, (other, _) in enumerate(frame.words):
        if len(other.look) != len(expected.look) or other.digit:
            continue
        u, v = map(int, frame.points[i])
        if max(abs(u - x), abs(v - y)) <= 11:
            continue
        if sum(a != b for a, b in zip(other.look, expected.look, strict=True)) <= min(
            2, len(expected.look) // 6
        ):
            return True
    return False


@dataclass
class Page:
    gray: np.ndarray
    frame: Frame
    glyphs: tuple | None
    rows: list[AddressHit]
    buttons: list
    choices: list
    marks: dict[str, list[AddressHit]]


class WindowPaper:
    """Supports check, radio, edit, select, button, text, and amount requests."""

    def __init__(self, models="models"):
        root = Path(models)
        self.address = WindowAddress(root)
        self.forms = ControlScorer(root / "window_control.npz")
        self.options = SelectScorer(root / "window_select.npz")
        self.scorer = Scorer(root / "window_point.npz")

    def _near_glyphs(self, gray, screen, kinds, cancel):
        h0, w0 = gray.shape
        groups = {"check": [], "radio": []}
        marks, regions = [], []
        for mark in self.address.box.detect(gray, cancel):
            if mark.kind in kinds:
                region = _reading_box(gray, mark, screen)
                if region:
                    marks.append(mark)
                    regions.append(region)
        outputs = mark_captions(self.address.ocr, gray, regions, cancel)
        for mark, (text, value) in zip(marks, outputs, strict=True):
            if value < 0.68 or not text:
                continue
            box = mark.left / w0, mark.top / h0, mark.right / w0, mark.bottom / h0
            groups[mark.kind].append(
                selected(
                    mark.centre, box, min(mark.confidence, value), text, mark.checked
                )
            )
        return groups

    def _page(self, screen, kinds, photo, cancel):
        h, w = screen.shape[:2]
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        if kinds - {"check", "radio"}:
            labels = _captions(self.address.ocr, gray, cancel)
            if labels is None:
                return None
        else:
            labels = []
        if kinds & {"edit", "select"}:
            labels = field_captions(self.address.ocr, gray, labels, cancel)
        if kinds & {"text", "amount"}:
            labels = confirmed_values(self.address.ocr, gray, labels, cancel)
        if "text" in kinds:
            labels += adjacent_tokens(labels, w, h)
        check(cancel)
        plain = normalize(gray) if photo and kinds & {"edit", "select"} else gray
        inputs, buttons, choices = (
            surrounds(gray) if kinds & {"edit", "button", "select"} else ([], [], [])
        )
        index = Frame((w, h), labels, [], inputs)
        rows = _readings(index, labels)
        glyphs = self.options.glyphs(plain) if "select" in kinds else None
        check(cancel)
        marks = (
            self._near_glyphs(gray, screen, kinds, cancel)
            if kinds & {"check", "radio"}
            else {}
        )
        return Page(plain, index, glyphs, rows, buttons, choices, marks)

    def _ask(self, page, kind, label):
        if kind in ("check", "radio"):
            return _unique(_seen(page.marks[kind], label, kind))
        frame = page.frame
        word = Word.parse(label)
        if kind == "amount" or (kind == "text" and amount(label)):
            readings = _seen(page.rows, label, "amount")
        else:
            readings = [
                r
                for r, (seen, _) in zip(page.rows, frame.words, strict=True)
                if seen.look == word.look and equivalent(r.text, label)
            ]
        unique = _unique(readings)
        if unique is None or unique.confidence < 0.82:
            return None
        if possible_duplicate(frame, unique, word):
            return None
        if kind in ("amount", "text"):
            return unique
        if kind == "button":
            if any(
                inside(unique.point, b, (frame.width, frame.height))
                for b in page.buttons
            ):
                return unique
            return None
        cue = Cue.parse(f"{KINDS[kind]} «{label}»")
        if kind == "select":
            hint = score(frame, page.glyphs, cue, kind)
        else:
            hint = self.forms.field(frame, page.gray, cue)
        if not hint or hint.confidence < self.scorer.threshold:
            return None
        # A nearby control scored for a similar label must still be on the
        # exact caption's line. The preview deliberately abstains on a
        # caption above a control, where ownership may be ambiguous.
        label_h = (unique.box[3] - unique.box[1]) * frame.height
        control_h = (hint.box[3] - hint.box[1]) * frame.height
        if (
            abs(unique.point[1] - hint.point[1]) > 0.6 * max(label_h, control_h)
            or unique.point[0] >= hint.point[0]
        ):
            return None
        if kind == "select":
            # Guard against small arrow-like text glyphs on the same line.
            w, h = frame.width, frame.height
            if not any(
                inside(hint.point, b, (w, h))
                and b[2] * w - hint.point[0] < (b[3] - b[1]) * h
                for b in page.choices
            ):
                return None
        return selected(
            hint.point, hint.box, min(hint.confidence, unique.confidence), unique.text
        )

    def locate(
        self,
        bgr,
        requests,
        *,
        photo=False,
        aspect=16 / 9,
        quad=None,
        cancel=lambda: False,
    ):
        """Return one AddressHit or None in request order, preserving role."""
        if not isinstance(requests, (tuple, list)) or len(requests) > 96:
            raise ValueError("expected at most 96 requests")
        kinds = set()
        for pair in requests:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("expected a role and a label")
            role, text = pair
            if (
                not isinstance(role, str)
                or (role not in KINDS and role != "amount")
                or not isinstance(text, str)
                or not 1 <= len(text) <= 128
                or not any(c.isalnum() for c in text)
                or any(
                    c in '«»"' or (not c.isprintable() and c not in "\u00a0\u202f")
                    for c in text
                )
            ):
                raise ValueError("invalid request")
            kinds.add(role)
        if not requests:
            return []
        screen, inv = self.address._input(bgr, photo, aspect, quad, cancel)
        if screen is None:
            return [None] * len(requests)
        page = self._page(screen, kinds, photo, cancel)
        if page is None:
            return [None] * len(requests)
        outputs = []
        for kind, label in requests:
            check(cancel)
            result = self._ask(page, kind, label)
            outputs.append(self.address._project(result, inv, screen, bgr))
        check(cancel)
        return outputs
