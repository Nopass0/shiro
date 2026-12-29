"""Read local labels from one screen image. Never operates input devices.

Coordinates are relative to the supplied image, including for perspective
photographs. A hit is visual evidence for a preview, not permission to act.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .panel import photo_box, rectify
from .quick_ocr import check
from .read_target import Word
from .window_box import BoxReader
from .window_locale import WindowLocale
from .window_panel import WindowPanel
from .window_units import CaptionReader

KINDS = {
    "check": "Покажи флажок",
    "radio": "Покажи переключатель",
    "select": "Покажи стрелку списка",
    "edit": "Покажи поле",
    "text": "Покажи",
    "button": "Покажи кнопку",
}


@dataclass(frozen=True, slots=True)
class AddressHit:
    point: tuple[int, int]
    box: tuple[float, float, float, float]
    confidence: float
    text: str
    checked: bool | None


def _reading_box(gray, mark, frame=None):
    """Find the ink to the right of one mark and before a separate column."""
    height, width = gray.shape
    side = max(mark.bottom - mark.top, mark.right - mark.left)
    _, y = mark.centre
    pad = max(16, round(side * 0.95))
    top, bottom = max(0, y - pad), min(height, y + pad)
    left = mark.right
    strip = gray[top:bottom, left : min(width, left + 46 * side)]
    if strip.shape[1] < side:
        return None
    mid = y - top
    band = max(3, round(side * 0.5))
    central = strip[max(0, mid - band) : mid + band]
    bg = int(np.median(central[:, : 2 * side]))
    signal = cv2.absdiff(strip, bg)
    peak = float(signal[:, : 3 * side].max())
    if peak < 28:
        return None
    ink = signal >= max(18, 0.36 * peak)
    columns = np.flatnonzero(ink[max(0, mid - band) : mid + band].any(axis=0))
    if len(columns) < 3:
        return None
    # A candidate edge may lie a pixel inside the box border. Do not
    # include this residual ink in the text crop.
    if columns[0] < 2:
        breaks = np.flatnonzero(np.diff(columns) >= 3)
        if not len(breaks) or columns[breaks[0]] > 0.26 * side:
            return None
        columns = columns[breaks[0] + 1 :]
    if len(columns) < 3 or columns[0] > 1.26 * side:
        return None
    # Derive typical space width from the text. Some native applications
    # keep a 13px glyph even when scaling captions by 150%.
    head = ink[:, columns[0] : columns[0] + 2 * side]
    rows = np.flatnonzero((head.sum(1) > 0) & (head.mean(1) < 0.90))
    if len(rows) < 4:
        return None
    line_height = min(2 * side, int(rows[-1] - rows[0] + 1))
    gaps = np.flatnonzero(np.diff(columns) > max(8, line_height * 1.12))
    start = int(columns[0])
    stop = int(columns[gaps[0] if len(gaps) else -1]) + 1
    if frame is not None:
        # A coloured status often follows a neutral caption with just
        # one space. Compare the ink, excluding antialiased edge pixels.
        strong = signal > max(20, peak * 0.34)
        rgb = frame[top:bottom, left : left + strip.shape[1]]
        breaks = np.flatnonzero(np.diff(columns) >= max(5, line_height * 0.36))
        for j, i in enumerate(breaks):
            a, b = int(columns[i]) + 1, int(columns[i + 1])
            if a >= stop:
                break
            reference = rgb[:, start:a][strong[:, start:a]]
            end = int(columns[breaks[j + 1]]) + 1 if j + 1 < len(breaks) else stop
            end = min(end, b + 2 * side)
            value = rgb[:, b:end][strong[:, b:end]]
            if len(value) < 4 or len(reference) < 4:
                continue
            diff = np.median(reference, axis=0) - np.median(value, axis=0)
            if np.ptp(diff) > 34:
                stop = a
                break
    if stop - start < 4:
        return None
    row_signal = ink[:, start:stop].sum(axis=1)
    rows = np.flatnonzero((row_signal > 0) & (row_signal < 0.83 * (stop - start)))
    if len(rows) < 4:
        return None
    # In tightly stacked controls a tall crop can include a sliver of
    # either neighbouring row. Keep detached accents within three pixels.
    splits = np.flatnonzero(np.diff(rows) > max(3, side * 0.24)) + 1
    if len(splits):
        rows = min(np.split(rows, splits), key=lambda span: abs(span.mean() - mid))
        if len(rows) < 4:
            return None
    entry, end = int(rows[0]), int(rows[-1]) + 1
    if abs(entry + end - mid * 2) > side * 0.95:
        return None
    pad = 3 if end - entry > 14 else 2
    return (
        max(left + 1, left + start - pad),
        max(0, top + entry - pad),
        min(width, left + stop + pad),
        min(height, top + end + pad),
    )


def equivalent(observed, label):
    # Literal units and separators beside a digit can change the value.
    def units(text):
        return "".join(c for c in text if c in "₽$€%№")

    def numeric(text):
        if not any(c.isdecimal() for c in text):
            return ""
        return "".join(c for c in text if c.isdecimal() or c in ".,:/-")

    word, seen = Word.parse(label), Word.parse(observed)
    return bool(
        seen.plain
        and word.look == seen.look
        and word.digit == seen.digit
        and units(label) == units(observed)
        and numeric(label) == numeric(observed)
    )


def _lookup(hits, label):
    selected = [row for row in hits if equivalent(row.text, label)]
    return selected[0] if len(selected) == 1 else None


class WindowAddress:
    """One serialized reader per caller, no frame or label reuse across calls."""

    def __init__(self, models="models"):
        self.models = Path(models)
        self.box = BoxReader(self.models / "window_box.npz")
        self.ocr = CaptionReader(self.models / "window_caption.onnx")
        self.panel = self.locale = None

    def clear(self):
        if self.locale is not None:
            self.locale.clear()

    def _input(self, bgr, photo, aspect, quad, cancel):
        check(cancel)
        if (
            not isinstance(bgr, np.ndarray)
            or bgr.dtype != np.uint8
            or bgr.ndim != 3
            or bgr.shape[2] != 3
            or min(bgr.shape[:2]) < 24
            or max(bgr.shape[:2]) > 4096
            or bgr.size > 3 * 4096 * 2304
        ):
            raise ValueError("Expected 24px to 4K uint8 BGR image")
        if not photo:
            if quad is not None:
                raise ValueError("Set photo=True when supplying corners")
            return bgr, None
        if quad is None:
            if self.panel is None:
                self.panel = WindowPanel(self.models)
            quad = self.panel.find(bgr, cancel)
            if quad is None:
                return None, None
        check(cancel)
        return rectify(bgr, quad, 1120, aspect)

    def _checks(self, frame, kind, cancel, *, photo=False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        marks, boxes = [], []
        marks_all = self.box.detect(gray, cancel)
        if photo:
            sharp = cv2.addWeighted(
                gray, 1.8, cv2.GaussianBlur(gray, (5, 5), 1.2), -0.8, 0
            )
            for mark in self.box.detect(sharp, cancel):
                if mark.confidence < 0.98:
                    continue
                x, y = mark.centre
                gap = max(5, (mark.bottom - mark.top) * 0.54)
                if any(
                    max(abs(x - a.centre[0]), abs(y - a.centre[1])) < gap
                    for a in marks_all
                ):
                    continue
                marks_all.append(mark)
            marks_all.sort(key=lambda a: (a.centre[1], a.centre[0]))
        for mark in marks_all:
            if mark.kind != kind:
                continue
            box = _reading_box(gray, mark, frame)
            if box:
                marks.append(mark)
                boxes.append(box)
        values = self.ocr.labels(gray, boxes, cancel)
        h, w = frame.shape[:2]
        rows = []
        for mark, (text, prob) in zip(marks, values, strict=True):
            conf = min(prob, mark.confidence)
            if text and conf >= 0.68:
                rows.append(
                    AddressHit(
                        mark.centre,
                        (mark.left / w, mark.top / h, mark.right / w, mark.bottom / h),
                        conf,
                        text,
                        mark.checked,
                    )
                )
        return rows

    @staticmethod
    def _project(hit, inv, frame, original):
        if hit is None or inv is None:
            return hit
        location = np.float32([[hit.point]]) / (np.float32(frame.shape[1::-1]) - 1)
        src = cv2.perspectiveTransform(location, inv)[0, 0]
        x, y = np.rint(src * (np.float32(original.shape[1::-1]) - 1)).astype(int)
        if not (0 <= x < original.shape[1] and 0 <= y < original.shape[0]):
            return None
        return AddressHit(
            (int(x), int(y)),
            tuple(photo_box(inv, hit.box)),
            hit.confidence,
            hit.text,
            hit.checked,
        )

    def scan(self, bgr, *, photo=False, aspect=16 / 9, quad=None, cancel=lambda: False):
        """Read checkbox captions, ordered by row, from pixels alone."""
        frame, inv = self._input(bgr, photo, aspect, quad, cancel)
        if frame is None:
            return []
        hits = self._checks(frame, "check", cancel, photo=photo)
        check(cancel)
        return [z for item in hits if (z := self._project(item, inv, frame, bgr))]

    def locate(
        self,
        bgr,
        labels,
        kind="check",
        *,
        photo=False,
        aspect=16 / 9,
        quad=None,
        cancel=lambda: False,
    ):
        """One advisory hit or None per supplied visible label, in request order."""
        if kind not in KINDS or isinstance(labels, (str, bytes)):
            raise ValueError("Expected a supported kind and a sequence of labels")
        if len(labels) > 64 or any(
            not isinstance(label, str)
            or not 1 <= len(label) <= 128
            or not any(c.isalnum() for c in label)
            or any(c in label for c in ("«", "»", '"', "\n"))
            for label in labels
        ):
            raise ValueError("Bad labels")
        try:
            frame, inv = self._input(bgr, photo, aspect, quad, cancel)
            if frame is None:
                return [None] * len(labels)
            if kind in {"check", "radio"}:
                rows = self._checks(frame, kind, cancel, photo=photo)
                hits = [_lookup(rows, label) for label in labels]
            else:
                if self.locale is None:
                    self.locale = WindowLocale(self.models)
                hits = []
                for label in labels:
                    query = f"{KINDS[kind]} «{label}»"
                    hint = self.locale.suggest(frame, query, cancel=cancel)
                    hits.append(
                        AddressHit(hint.point, hint.box, hint.confidence, "", None)
                        if hint
                        else None
                    )
            check(cancel)
            return [self._project(hit, inv, frame, bgr) for hit in hits]
        finally:
            self.clear()
