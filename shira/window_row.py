"""Preview a numbered row in the currently visible part of a list.

This reader shares the ordinary Watch detection and privacy pass. It never
requests movement, stores screenshots, uses a fixed vocabulary, or emits input.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check
from .window_units import CaptionReader

ROW = re.compile(r"([a-z]{2,24}|[а-я]{2,24}) ([0-9]{3,9})")
MAX_PROPOSALS = 48


def projected(gray, label):
    """Recover whole rows when an edge touches a word or splits off a suffix.

    Candidate bounds come from ink alone, without list geometry or metadata.
    Restrict the additional pass to horizontal dark text on a light background.
    """
    h, w = gray.shape
    name, number = label.split(" ")
    ink = cv2.threshold(gray, 180, 1, cv2.THRESH_BINARY_INV)[1]
    # Remove window edges and gridlines. Keep short vertical characters.
    long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((61, 1), np.uint8))
    ink = cv2.subtract(ink, long)
    counts = ink.sum(1)
    bands = np.flatnonzero(
        np.diff(np.r_[0, (counts >= 4) & (counts < 0.85 * w), 0])
    ).reshape(-1, 2)
    for top, bottom in bands:
        size = int(bottom - top)
        if not 8 <= size <= 43 or top < 2 or bottom > h - 2:
            continue
        cols = np.flatnonzero(ink[top:bottom].any(0))
        breaks = np.flatnonzero(np.diff(cols) - 1 >= max(11, size * 0.8)) + 1
        for chunk in np.split(cols, breaks):
            if len(chunk) < 11:
                continue
            l, r = int(chunk[0]), int(chunk[-1] + 1)
            if (
                not (len(label) - 1) * size * 0.26
                < r - l
                <= (len(label) + 2) * size * 1.25
                or l < 2
                or r > w - 2
            ):
                continue
            # A short suffix-sized run separated by a word gap is required.
            widths = np.diff(chunk) - 1
            split = int(widths.argmax())
            if widths[split] < 3 or chunk[split] - l < len(name) * size * 0.24:
                continue
            if (
                not len(number) * size * 0.26
                <= r - chunk[split + 1]
                <= len(number) * size * 1.16
            ):
                continue
            yield (
                (l - 2) / w,
                (int(top) - 2) / h,
                (r + 2) / w,
                (int(bottom) + 2) / h,
                "",
                0.0,
            )


def candidates(gray, parts, label):
    """The first network supplies proposals, not a spelling correction."""
    from .watch import distinct

    name, code = label.split(" ")
    likely = []
    for part in parts:
        word = part[4].lower()
        # Keep near numbers and possible spelling errors. The second model
        # must read the complete original image without seeing the request.
        if word.startswith(name + " ") or word.endswith(" " + code):
            likely.append(part)
    for span in projected(gray, label):
        likely.append(span)
        if len(likely) > 3 * MAX_PROPOSALS:
            return []
    return distinct(likely)


def fields(gray, span):
    """Return the whole label and the visible number, when separated by a gap."""
    h, w = gray.shape
    l, t, r, b = (
        round(q * extent) for q, extent in zip(span[:4], (w, h, w, h), strict=True)
    )
    if not (0 <= l < r <= w and 0 <= t < b <= h and 10 <= b - t <= 56):
        return None
    patch = gray[t:b, l:r]
    if patch.size < 50:
        return None
    background = int(np.median(np.r_[patch[0], patch[-1], patch[:, 0], patch[:, -1]]))
    ink = cv2.absdiff(patch, background) > 59
    # A detector's padding can touch the viewport. Keep the last row only
    # if a full strip of background still separates the letters from its edge.
    if (t == 0 and ink[0].any()) or (b == h and ink[-1].any()):
        return None
    columns = ink.any(0)
    active = np.flatnonzero(columns)
    if not len(active):
        return None
    # A separate OCR box can be a fragment of a longer identifier. Avoid
    # taking a suffix, punctuation mark or digit outside the detected box.
    pad = max(3, (b - t) // 3)
    for left, right in [(max(0, l - pad), l), (r, min(w, r + pad))]:
        if right > left:
            strip = gray[t + 1 : b - 1, left:right]
            marked = cv2.absdiff(strip, background) > 59
            # A frame or a vertical separator extends beyond the text.
            # Only disregard complete columns across adjacent rows.
            if right == l and np.any(marked):
                below = min(h, b + (b - t) // 2)
                above = max(0, t - (b - t) // 2)
                if below - above >= 1.5 * (b - t):
                    wall = cv2.absdiff(gray[above:below, left:right], background) > 59
                    marked[:, wall.all(0)] = False
            if np.any(marked):
                return None
    runs = np.flatnonzero(np.diff(np.r_[0, ~columns, 0])).reshape(-1, 2)
    gaps = [
        (int(end - start), int(end))
        for start, end in runs
        if start > active[0] + 4 and end < active[-1] - 4
    ]
    if not gaps:
        return None
    gap, first = max(gaps)
    if gap < 3:
        return None
    return (l, t, r, b), (l + first - 1, t, r, b)


def _complete_edges(gray, entry):
    """A Sobel crop can miss the serif of a glyph next to a window border.

    Only absorb adjacent ink connected to an existing edge pixel. The complete
    word and the enlarged margin must still pass fields(), then all OCR gates.
    """
    h, w = gray.shape
    l, t, r, b = (round(q * n) for q, n in zip(entry[:4], (w, h, w, h), strict=True))
    if not (0 < t < b < h and 2 <= l < r <= w - 2):
        return entry
    body = gray[t:b]
    if l >= 4 and np.any((body[:, l] < 196) & (body[:, l - 1] < 196)):
        l -= 2
    if r <= w - 4 and np.any((body[:, r - 1] < 196) & (body[:, r] < 196)):
        r += 2
    return (l / w, entry[1], r / w, *entry[3:])


class VisibleRow:
    """Use independent full-line and digit-only readings on a bounded shortlist."""

    def __init__(self, models, *, table=False):
        self.table = table
        name = "window_table.onnx" if table else "window_caption.onnx"
        self.reader = CaptionReader(Path(models) / name)
        self.clear()

    def clear(self):
        self.cache = {}
        self.recent = 0.0

    def _lines(self, gray, boxes, previous, cancel):
        """Reuse the first vote on unchanged ink, never a position or decision."""
        keys, fresh = [], {}
        for box in boxes:
            x, y, r, b = box
            patch = np.ascontiguousarray(gray[y:b, x:r])
            key = (patch.shape, hashlib.blake2b(patch, digest_size=16).digest())
            keys.append(key)
            if key not in previous:
                fresh[key] = box
        if fresh:
            votes = self.reader._read(gray, list(fresh.values()), cancel, height=25)
            previous.update(zip(fresh, votes, strict=True))
        check(cancel)
        self.cache = {key: previous[key] for key in keys}
        self.recent = time.monotonic()
        # Preserve every occurrence, including duplicates at different positions.
        return [self.cache[key] for key in keys]

    def locate(self, frame, parts, label, cancel):
        previous = self.cache if time.monotonic() - self.recent < 8.0 else {}
        self.clear()
        check(cancel)
        target = label.lower()
        if not ROW.fullmatch(target):
            return None
        from .watch import same

        # A wider, more confident but non-exact reading can suppress an
        # exact crop during overlap removal. Keep the original vetoes.
        exact = [part for part in parts if part[4].lower() == target]
        if any(not same(exact[0], part) for part in exact[1:]):
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = candidates(gray, parts, target)
        # A table includes multiple separated digit columns per row. Keep
        # *all* their candidates, including every duplicate position.
        if not 1 <= len(found) <= MAX_PROPOSALS * (2 if self.table else 1):
            return None
        if self.table:
            found = [_complete_edges(gray, entry) for entry in found]
        first = [i for i, entry in enumerate(found) if exact and same(exact[0], entry)]
        if exact and len(first) != 1:
            return None
        pairs = [fields(gray, entry) for entry in found]
        if first and pairs[first[0]] is None:
            return None
        valid = [i for i, pair in enumerate(pairs) if pair is not None]
        if not valid:
            return None
        boxes = [pairs[i][0] for i in valid]
        initial = self._lines(gray, boxes, previous, cancel)
        strong = [i for i, (s, _) in zip(valid, initial, strict=True) if s == target]
        number = target.split(" ")[1]
        if strong:
            if len(strong) != 1 or (first and first != strong):
                return None
            index = strong[0]
            _, confidence = initial[valid.index(index)]
            if confidence < 0.90:
                return None
            full = [confidence]
            _, top, _, bottom = pairs[index][0]
            heights = (22, 27, 24) if bottom - top <= 20 else (22, 27)
        else:
            # On tiny print enlarging to 25 px can mix visually identical
            # Latin and Cyrillic letters. A unique number may nominate one
            # small row for closer inspection. It gets no full-text vote.
            possible = [
                i
                for i, (s, _) in zip(valid, initial, strict=True)
                if i in first or s.endswith(" " + number)
            ]
            if len(possible) != 1:
                return None
            index = possible[0]
            _, top, _, bottom = pairs[index][0]
            if bottom - top > 20:
                return None
            full = []
            heights = (22, 19, 18, 16, 14)
        pair = pairs[index]
        digits = []
        for height in heights:
            (line, score), (suffix, certainty) = self.reader._read(
                gray, pair, cancel, height=height
            )
            if line == target and score >= 0.90:
                full.append(score)
            if suffix == number and certainty >= 0.92:
                digits.append(certainty)
            elif certainty >= 0.92 and suffix.isascii() and suffix.isdigit():
                return None
            if len(full) >= 2 and digits:
                break
        if len(full) < 2 or not digits:
            return None
        check(cancel)
        return (*found[index][:4], label, min(*full, *digits))
