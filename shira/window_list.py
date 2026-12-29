"""Read-only search in a homogeneous light list of numbered references.

The caller owns the window and all input. This algorithm only receives pixels.
It requests a wheel step or a return to an edge through a narrow callback.
A successful result describes a just-verified view, never an input permit.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check
from .window_units import CaptionReader

MAX_ROWS = 4096
MAX_STEPS = 1800
REFERENCE = re.compile(r"([a-zа-яё]{2,24}) ([0-9]{3,9})")


class Unclear(ValueError):
    """The image, motion or text is too ambiguous for a unique suggestion."""


def key(value):
    if not isinstance(value, str) or len(value) > 40:
        raise Unclear("query")
    parsed = REFERENCE.fullmatch(value.strip().lower())
    if not parsed:
        raise Unclear("query")
    return parsed.groups()


def signature(image):
    return hashlib.blake2s(np.ascontiguousarray(image), digest_size=16).digest()


def pixels(image):
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
    ):
        raise Unclear("pixels")
    h, w = image.shape[:2]
    if not 160 <= h <= 1080 or not 240 <= w <= 1920:
        raise Unclear("size")
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


@dataclass(frozen=True, slots=True)
class Layout:
    header: int
    pitch: int
    rows: int
    first: int
    split: int
    stop: int
    cell: int
    count: int

    @classmethod
    def infer(cls, gray, digits):
        """Estimate the row period, first column and width of tabular digits."""
        h, w = gray.shape
        # Report view has a thin shaded header and a uniform body.
        last = np.flatnonzero((gray < 243).sum(1) > 0.86 * w)
        if not len(last) or not 10 <= last[-1] < min(95, h // 4):
            raise Unclear("header")
        y = int(last[-1] + 1)
        ink = gray[y:] < 186
        bands = spans(ink.sum(1) >= 3)
        bands = bands[np.diff(bands).ravel() >= 6]
        if len(bands) < 6:
            raise Unclear("bands")
        pitch = round(float(np.median((bands[2:, 0] - bands[:-2, 0]) / 2)))
        if not 15 <= pitch <= 56:
            raise Unclear("pitch")
        n = (h - y) // pitch
        if not 6 <= n <= 64 or not n <= len(bands) <= n + 1:
            raise Unclear("row count")
        offsets = bands[:n, 0] - np.arange(n) * pitch
        if (
            offsets.min() < 0
            or offsets.max() > pitch * 0.48
            or np.ptp(offsets) > pitch * 0.25
        ):
            raise Unclear("irregular")
        wide = spans(~ink.any(axis=0))
        windows = [
            int(a)
            for a, b in wide
            if b - a > pitch * 0.65 and a > 2 * pitch and b < w - 2 * pitch
        ]
        if not windows:
            raise Unclear("columns")
        stop = windows[0]
        if stop > w * 0.72:
            raise Unclear("first column")
        # A descender can occupy the initial pixel line of the next cell.
        # Keep a little space on both sides of the median text baseline.
        offset = max(
            0,
            int(
                (
                    np.median(bands[:n, 0] + bands[:n, 1] - 2 * np.arange(n) * pitch)
                    - pitch
                )
                / 2
            ),
        )
        first = y + min(offset, max(0, int(offsets.min()) - 1))
        profile = ink[: n * pitch, :stop].any(0)
        breaks = [
            (int(b - a), int(a), int(b))
            for a, b in spans(~profile)
            if a > 0 and b < stop
        ]
        if not breaks:
            raise Unclear("separator")
        gap, left, right = max(breaks)
        cell = round((stop - right + 1) / digits)
        if (
            gap < 3
            or min(left, right) < pitch
            or not pitch * 0.25 <= cell <= pitch * 0.85
        ):
            raise Unclear("digit width")
        split = right - 1
        if abs(split + digits * cell - stop) > cell * 0.5:
            raise Unclear("non-tabular reference")
        return cls(y, pitch, n, first, split, stop, cell, digits)

    def box(self, i):
        y = self.first + self.pitch * i
        return (1, y, self.stop + 4, y + self.pitch)

    def marks(self, gray, i):
        """Keep each distinct prefix or digit as an exact pixel signature.

        Repeated positions, font widths or antialiasing phases may map to
        multiple signatures for one glyph. They are never compared fuzzily.
        """
        x, y, _, b = self.box(i)
        end = min(y + self.pitch, gray.shape[0])
        line = gray[y:end]
        if end - y < self.pitch * 0.82:
            raise Unclear("clipped row")
        right = self.split + self.count * self.cell
        line = line[:, x:right]
        if end != b:
            line = cv2.copyMakeBorder(
                line, 0, b - end, 0, 0, cv2.BORDER_CONSTANT, value=255
            )
        if (line < 186).sum() < self.pitch or (line < 186).mean() > 0.65:
            raise Unclear("blank row")
        keys = [signature(line[:, : self.split - x])]
        for j in range(self.count):
            col = self.split - x + j * self.cell
            # The outermost antialiasing pixel can belong to the previous
            # digit. Preserve all central pixels and never interpolate.
            patch = line[:, col + 1 : col + self.cell - 1]
            if np.count_nonzero(patch < 186) < 5:
                raise Unclear("blank cell")
            keys.append(signature(patch))
        return tuple(keys)

    def row_hashes(self, gray):
        values = []
        for row in range(self.rows):
            _, y, _, _ = self.box(row)
            # Remove bottom padding, which can be clipped on the final line.
            values.append(signature(gray[y : y + self.pitch * 4 // 5]))
        return tuple(values)


def overlap(a, b):
    common = [k for k in range(2, min(len(a), len(b))) if a[-k:] == b[:k]]
    if len(common) != 1:
        raise Unclear("overlap")
    return common[0]


class Alphabet:
    """A per-list identity table learned from unrestricted OCR, never labels."""

    def __init__(self, reader, cancel, *, reuse=True):
        self.reuse = reuse
        self.reader = reader
        self.cancel = cancel
        self.votes = defaultdict(Counter)
        self.learned = {}
        self.reads = 0
        self.cached = 0

    def learn(self, gray, layout, ids, marks):
        if not ids:
            return
        boxes = [layout.box(i) for i in ids]
        values = self.reader.read_all(gray, boxes, self.cancel)
        self.reads += len(ids)
        for keys, (word, score) in zip(marks, values, strict=True):
            try:
                prefix, number = key(word)
            except Unclear:
                continue
            if len(number) != layout.count or score < 0.92:
                continue
            for glyph, letter in zip(keys, (prefix, *number), strict=True):
                counts = self.votes[glyph]
                counts[letter] += 1
        # A single dropped stroke in a long label can corrupt one digit
        # even when the *average* confidence is high. All votes originate
        # from different positions in the observed list, without replay.
        for glyph, counts in self.votes.items():
            ranked = counts.most_common(2)
            letter, n = ranked[0]
            if n >= 3 and (len(ranked) == 1 or n >= 4 * ranked[1][1]):
                if glyph in self.learned and self.learned[glyph] != letter:
                    raise Unclear("glyph disagreement")
                self.learned[glyph] = letter
            elif glyph in self.learned:
                raise Unclear("glyph disagreement")

    def decode(self, keys):
        values = [self.learned.get(k) for k in keys]
        if any(c is None for c in values):
            return None
        return values[0], "".join(values[1:])

    def update(self, gray, layout, ids):
        cells = [layout.marks(gray, i) for i in ids]
        new = [
            j for j, k in enumerate(cells) if not self.reuse or self.decode(k) is None
        ]
        self.cached += len(cells) - len(new)
        self.learn(gray, layout, [ids[j] for j in new], [cells[j] for j in new])
        if len(self.votes) > 200:
            raise Unclear("glyph budget")
        return cells

    def verify(self, gray, layout, i, wanted):
        readings = [
            self.reader._read(gray, [layout.box(i)], self.cancel, height=h)[0]
            for h in (22, 17, 25)
        ]
        self.reads += len(readings)
        # The exact central glyphs of every digit were checked independently
        # across the list. Verify the candidate by reading the isolated
        # numeric suffix in addition to the complete caption.
        _, y, r, b = layout.box(i)
        x = layout.split - max(1, layout.cell // 4)
        raw = self.reader._read(gray, [(x, y, r, b)], self.cancel, height=22)[0]
        self.reads += 1
        votes = 0
        for word, score in readings:
            try:
                seen = key(word)
            except Unclear:
                continue
            if seen == wanted and score >= 0.9:
                votes += 1
        return votes >= 2 and raw[0] == wanted[1] and raw[1] >= 0.92


@dataclass(frozen=True, slots=True)
class Selection:
    x: int
    y: int
    box: tuple
    digest: bytes

    def current(self, image):
        return signature(image) == self.digest


@dataclass(slots=True)
class Stats:
    rows: int = 0
    moves: int = 0
    replay: int = 0
    cache_hits: int = 0
    reads: int = 0
    learned: int = 0
    reason: str = "incomplete"


class ListSearch:
    """Start at the first viewport. Return a unique verified position or None."""

    def __init__(self, models="models", *, reuse=True):
        self.reuse = reuse
        self.reader = CaptionReader(Path(models) / "window_caption.onnx")
        self.stats = Stats()

    def locate(
        self, initial, query, move: Callable[[str], np.ndarray], cancel=lambda: False
    ):
        stats = self.stats = Stats()
        table = Alphabet(self.reader, cancel, reuse=self.reuse)
        try:
            check(cancel)
            hit = self._scan(initial, key(query), move, table, stats, cancel)
            check(cancel)
            stats.reason = "unique"
            return hit
        except Unclear as e:
            stats.reason = str(e)
            return None
        finally:
            stats.reads = table.reads
            stats.cache_hits = table.cached
            stats.learned = len(table.learned)

    def _scan(self, initial, wanted, move, table, stats, cancel):
        def ask(action, replay=False):
            check(cancel)
            if stats.moves >= MAX_STEPS:
                raise Unclear("step budget")
            frame = move(action)
            check(cancel)
            stats.moves += 1
            stats.replay += int(replay)
            if (
                not isinstance(frame, np.ndarray)
                or frame.shape != initial.shape
                or frame.dtype != np.uint8
            ):
                raise Unclear("size")
            return frame

        gray = pixels(initial)
        layout = Layout.infer(gray, len(wanted[1]))
        header = signature(gray[: layout.header])

        def observe(frame):
            gray = pixels(frame)
            if signature(gray[: layout.header]) != header:
                raise Unclear("changed header")
            return gray, layout.row_hashes(gray)

        if not np.array_equal(initial, ask("top")):
            raise Unclear("start")
        values = []
        hashes = []
        positions = []
        page = 0
        offset = 0
        first = signature(initial)
        prev = layout.row_hashes(gray)
        while True:
            check(cancel)
            if len(values) + layout.rows - offset > MAX_ROWS:
                raise Unclear("row budget")
            end = layout.rows
            while end > offset:
                _, y, r, b = layout.box(end - 1)
                if np.any(gray[y:b, :r] < 186):
                    break
                end -= 1
            ids = list(range(offset, end))
            values.extend(table.update(gray, layout, ids))
            positions.extend((page, i) for i in ids)
            stats.rows = len(values)
            next_frame = ask("down")
            after, keys = observe(next_frame)
            if prev == keys:
                if not page or not np.array_equal(next_frame, ask("bottom")):
                    raise Unclear("end")
                break
            if end < layout.rows:
                raise Unclear("unexpected blank row")
            offset = overlap(prev, keys)
            hashes.append(signature(next_frame))
            prev = keys
            gray = after
            page += 1
        matches = []
        for cells, location in zip(values, positions, strict=True):
            if (seen := table.decode(cells)) is None:
                raise Unclear("unread")
            if seen == wanted:
                matches.append(location)
        if len(matches) != 1:
            raise Unclear("ambiguous" if matches else "absent")
        target, i = matches[0]
        if page != target:
            next_frame = ask("top", True)
            if signature(next_frame) != first:
                raise Unclear("changed top")
            for j in range(target):
                next_frame = ask("down", True)
                if signature(next_frame) != hashes[j]:
                    raise Unclear("changed replay")
        if signature(next_frame) != (hashes[target - 1] if target else first):
            raise Unclear("changed target")
        gray = pixels(next_frame)
        if not table.verify(gray, layout, i, wanted):
            raise Unclear("unconfirmed")
        check(cancel)
        l, t, r, b = layout.box(i)
        return Selection(
            (l + r) // 2,
            (t + b) // 2,
            (l, t, r, min(b, gray.shape[0])),
            signature(next_frame),
        )
