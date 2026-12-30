"""A visible document number and folder are separate pieces of evidence.

The caller supplies the current window after the privacy scan. There is no
scrolling or click capability, no off-screen history and no dictionary.
"""

from __future__ import annotations

import hashlib
import time

import cv2
import numpy as np

from .quick_ocr import check
from .window_list import Unclear, spans
from .window_names_read import (
    Names,
    confirm_number,
    header_language,
    multiscale,
    parse,
    row_grid,
    separators,
)


def pane(gray):
    """Locate one heading rule, allowing title bars and window margins."""
    h, w = gray.shape
    if min(h, w) < 110:
        raise Unclear("size")
    dark = cv2.threshold(gray, 220, 1, cv2.THRESH_BINARY_INV)[1]
    # A Win32 header's engraved divider is interrupted by one bright
    # pixel at column boundaries. Require clear space just below it.
    lines = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    lines = lines[:-1] & (gray[1:] > 235)
    rules = np.flatnonzero(lines.sum(1) >= 150)
    if len(rules) > 20:
        raise Unclear("busy")
    candidates = []
    for y in rules:
        y = int(y)
        if y < 16 or y + 90 >= h:
            continue
        for x, r in spans(lines[y]):
            x, r = int(x), int(r)
            if r - x < 150:
                continue
            first = max(0, y - 59)
            block = dark[first:y, x:r]
            # Find the beginning of the two or three vertical separators.
            # A solid title bar is not a continuation of those separators.
            border = np.flatnonzero(block.sum(1) > 0.82 * (r - x))
            if len(border):
                first += int(border[-1]) + 1
            if y - first < 16:
                continue
            solid = np.minimum.accumulate(dark[first:y, x:r][::-1], axis=0)
            height = int(np.count_nonzero(solid.sum(1) >= 2))
            top = y - height
            try:
                cols = separators(gray[top : y + 1, x:r])
            except Unclear:
                continue
            candidates.append((x, top, r, y, cols))
    if len(candidates) != 1:
        raise Unclear("tables")
    x, top, r, y, cols = candidates[0]
    if r - x < w * 0.55:
        raise Unclear("narrow pane")
    edges = np.flatnonzero(dark[y + 1 :, x:r].sum(1) > 0.72 * (r - x))
    end = y + 1 + int(edges[0]) if len(edges) else h
    if end < h - 60 or h - end > h * 0.12:
        raise Unclear("interrupted")
    crop = gray[top:end, x:r]
    if np.any(crop[y + 1 - top :, cols[-1][2] + 3 :] < 186):
        raise Unclear("extra column")
    return x, top, crop, cols


def candidates(gray, boxes, number, table, numbers, cancel):
    """Only exclude a row if two readers agree it cannot equal the request."""
    predictions = table._read(gray, boxes, cancel, height=22)
    digits = []
    for i in range(0, len(boxes), 10):
        digits.extend(numbers.read(gray, boxes[i : i + 10], cancel, (22,)))
    found = []
    for i, ((a, p), [(b, q)]) in enumerate(zip(predictions, digits, strict=True)):
        if a == number or b == number:
            confirm_number(gray, boxes[i], number, table, numbers, cancel)
            found.append((i, p))
        elif (
            a.isdigit()
            and p >= 0.90
            and (
                (a == b and q >= 0.70)
                or (
                    len(a) == len(b) == len(number)
                    and sum(u == v != n for u, v, n in zip(a, b, number, strict=True))
                    >= 2
                )
            )
        ):
            # The digit model can reject a final glyph. It is still a
            # different row if both models agree on two other differences.
            continue
        else:
            # A single changed or missing digit needs full verification.
            confirm_number(gray, boxes[i], a, table, numbers, cancel)
    if not 1 <= len(found) <= 8:
        raise Unclear("candidate count")
    return found


class _Batches:
    """One frame of raw OCR. Keep the entire batch together.

    The caption model pads inputs according to the widths of other crops in
    the same batch. Reusing a single line out of context could change its
    vote. The crop pixels, order, dimensions and reading settings must all
    match. Keys never contain coordinates, labels supplied by the user or
    screenshots. Decisions are always recomputed.
    """

    def __init__(self, reader):
        self.reader = reader
        self.current = {}
        self.previous = {}

    def begin(self, reuse):
        self.previous = self.current if reuse else {}
        self.current = {}

    def _run(self, key, gray, boxes, cancel, method, *args, **kwargs):
        check(cancel)
        batch = hashlib.blake2b(digest_size=24)
        for x, y, r, b in boxes:
            patch = np.ascontiguousarray(gray[y:b, x:r])
            for size in patch.shape:
                batch.update(size.to_bytes(4, "little"))
            batch.update(patch)
        tag = (key, batch.digest())
        if tag in self.current:
            check(cancel)
            return self.current[tag]
        result = self.previous.get(tag)
        if result is None:
            result = method(gray, boxes, *args, **kwargs)
        check(cancel)
        if len(self.current) < 96:
            self.current[tag] = result
        return result

    def _read(self, gray, boxes, cancel, *, height):
        return self._run(
            height, gray, boxes, cancel, self.reader._read, cancel, height=height
        )

    def read(self, gray, boxes, cancel, heights):
        return self._run(
            heights, gray, boxes, cancel, self.reader.read, cancel, heights
        )


class _Words(_Batches):
    def read(self, gray, boxes, heights=(19, 22, 25), *, lang=None):
        # Caller already checks cancellation between the name passes.
        return self._run(
            (heights, lang),
            gray,
            boxes,
            lambda: False,
            self.reader.read,
            heights,
            lang=lang,
        )


class VisibleFolder:
    """Match three columns on the current frame. Retain one OCR batch set."""

    def __init__(self, model, caption, table, numbers):
        self.names = _Words(Names(model))
        self.caption = _Batches(caption)
        self.table = _Batches(table)
        self.numbers = _Batches(numbers)
        self._sessions = (self.names, self.caption, self.table, self.numbers)
        self.clear()

    def clear(self):
        self._recent = 0.0
        for item in self._sessions:
            item.begin(False)

    def locate(self, frame, label, cancel):
        reuse = 0.0 < self._recent and time.monotonic() - self._recent < 8.0
        for item in self._sessions:
            item.begin(reuse)
        self._recent = 0.0
        try:
            check(cancel)
            try:
                outcome = self._locate(frame, label, cancel)
            except Unclear:
                outcome = None
            check(cancel)
            self._recent = time.monotonic()
            return outcome
        finally:
            for item in self._sessions:
                item.previous.clear()
            if not self._recent:
                self.clear()

    def _locate(self, frame, label, cancel):
        word, number, folder = parse(label)
        if folder is None or label.strip() != label:
            raise Unclear("folder")
        x, y, gray, cols = pane(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        start, pitch, count, _ = row_grid(gray, cols)
        lang = header_language(gray, cols, self.caption, self.names, cancel)
        if lang == int(word.isascii()):
            raise Unclear("script")

        def box(i, j):
            l, _, r, _ = cols[j]
            t = start + i * pitch
            return l, t, r, t + pitch

        options = candidates(
            gray,
            [box(i, 1) for i in range(count)],
            number,
            self.table,
            self.numbers,
            cancel,
        )
        readings = multiscale(
            gray,
            [box(i, 0) for i, _ in options],
            self.caption,
            self.names,
            lang,
            cancel,
        )
        found = []
        for (i, score), name in zip(options, readings, strict=True):
            if not name or not name.isalpha():
                raise Unclear("uncertain name")
            if name != word:
                continue
            area = box(i, 2)
            [(value, p)] = self.table._read(gray, [area], cancel, height=22)
            confirm_number(gray, area, value, self.table, self.numbers, cancel)
            if value == folder:
                found.append((box(i, 0), min(p, score)))
        if len(found) != 1 or found[0][1] < 0.90:
            raise Unclear("unique")
        (l, t, r, b), score = found[0]
        ink = cv2.findNonZero(
            cv2.threshold(gray[t:b, l:r], 185, 1, cv2.THRESH_BINARY_INV)[1]
        )
        if ink is None:
            raise Unclear("empty")
        a, _, w, _ = cv2.boundingRect(ink)
        if a < 1 or a + w >= r - l:
            raise Unclear("truncated")
        h, width = frame.shape[:2]
        check(cancel)
        return (
            (x + l + a - 1) / width,
            (y + t) / h,
            (x + l + a + w + 1) / width,
            (y + b) / h,
            label,
            score,
        )
