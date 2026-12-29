"""Pixel-only search for a name, document number and optional folder number.

An experimental reader for a private three-column list. It receives client
frames and explicit wheel callbacks. It has no input or OS access.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.window_names_read import Names
from shira.quick_ocr import check
from shira.window_compare import headings
from shira.window_list import (
    MAX_ROWS,
    MAX_STEPS,
    Selection,
    Unclear,
    overlap,
    pixels,
    signature,
    spans,
)
from shira.window_numbers import Numbers
from shira.window_units import CaptionReader

ASK = re.compile(r"([a-z]{3,16}|[а-яё]{3,16}) ([0-9]{3,8})(?: \| ([0-9]{2,8}))?")
HEADERS = (("document", "number", "folder"), ("документ", "номер", "папка"))


def parse(value):
    match = (
        ASK.fullmatch(value.strip().lower())
        if isinstance(value, str) and len(value) < 48
        else None
    )
    if not match:
        raise Unclear("query")
    return match.groups()


def mode(readings, minimum=0.7):
    if not readings:
        return ""
    counts = Counter(word for word, score in readings if word and score >= minimum)
    if not counts:
        return ""
    token, n = counts.most_common(1)[0]
    return token if n * 2 > len(readings) else ""


def read_names(gray, boxes, caption, small, lang, cancel):
    """The small model must read the accent independently of the general OCR."""
    # A descender from the preceding row can occupy the first scanline.
    # Move the band only if the following two scanlines are blank. This
    # preserves a dot or accent on the current row and its own descenders.
    clipped = []
    for x, y, r, b in boxes:
        if not np.any(gray[y + 1 : y + 3, x:r] < 186):
            y += 1
            b = min(gray.shape[0], b + 1)
        clipped.append((x, y, r, b))
    boxes = clipped
    legacy = [caption._read(gray, boxes, cancel, height=h) for h in (19, 22, 25)]
    tiny = (
        small.read(gray, boxes, lang=lang) if small is not None else [None] * len(boxes)
    )
    for row, new in zip(zip(*legacy, strict=True), tiny, strict=True):
        old = mode(row, 0.90)
        if not new:
            yield old
            continue
        word = mode(new)
        # The general reader has one shared class for е and ё. It cannot
        # decide the accent. Require agreement on the rest of the spelling.
        normalized = word.replace("ё", "е")
        yield word if word and normalized == old else ""


def confirm_number(gray, box, target, caption, numbers, cancel):
    # A blurred glyph near the decision boundary can be consistent at a
    # nearby size. Collect two strong readings from the number verifier.
    # Never hide a conflicting result by repeatedly resizing.
    raw = caption._read(gray, [box], cancel, height=22)[0]
    if raw[0] != target or not target.isdigit():
        raise Unclear("numeric conflict")
    if raw[1] < 0.90:
        for height in (18, 26):
            [(word, p)] = caption._read(gray, [box], cancel, height=height)
            if word != target or p < 0.90:
                raise Unclear("numeric review")
    votes = 0
    for heights in ((19, 22, 25), (18, 26)):
        for word, p in numbers.read(gray, [box], cancel, heights)[0]:
            if word and word != target:
                raise Unclear("numeric conflict")
            votes += int(word == target and p >= 0.70)
        if votes >= 2:
            return
    raise Unclear("numeric review")


@dataclass
class Stats:
    rows: int = 0
    moves: int = 0
    replay: int = 0
    ocr_numbers: int = 0
    cache_hits: int = 0
    candidates: int = 0
    checked_names: int = 0
    reason: str = "incomplete"


@dataclass(frozen=True)
class Layout:
    top: int
    pitch: int
    rows: int
    columns: tuple
    start: int
    advance: int
    length: int
    language: int

    @classmethod
    def detect(cls, gray, caption, length, cancel):
        heads = headings(gray, 85)
        if len(heads) != 3:
            raise Unclear("columns")
        titles = tuple(
            word for word, p in caption.read_all(gray, heads, cancel) if p >= 0.9
        )
        if titles not in HEADERS:
            raise Unclear("header")
        top = heads[0][3] + 1
        ink = gray[top:] < 186
        bands = spans(ink.sum(1) >= 3)
        bands = bands[np.diff(bands).ravel() >= 6]
        if len(bands) < 6:
            raise Unclear("bands")
        pitch = round(np.median((bands[2:, 0] - bands[:-2, 0]) / 2))
        if not 15 <= pitch <= 54:
            raise Unclear("pitch")
        rows = len(ink) // pitch
        if not 6 <= rows <= 48 or not rows <= len(bands) <= rows + 1:
            raise Unclear("count")
        offsets = bands[:rows, 0] - np.arange(rows) * pitch
        if (
            offsets.min() < 0
            or offsets.max() > pitch * 0.48
            or np.ptp(offsets) > pitch * 0.25
        ):
            raise Unclear("rows")
        a, _, r, _ = heads[1]
        axis = np.flatnonzero(ink[: pitch * rows, a:r].any(0)) + a
        if not len(axis):
            raise Unclear("numbers")
        advance = round((int(axis[-1]) - int(axis[0]) + 2) / length)
        if not pitch * 0.25 <= advance <= pitch * 0.82:
            raise Unclear("width")
        return cls(
            top,
            pitch,
            rows,
            tuple(heads),
            int(axis[0]) - 1,
            advance,
            length,
            HEADERS.index(titles),
        )

    def box(self, i, j):
        x, _, r, _ = self.columns[j]
        top = self.top + i * self.pitch
        return (x, top, r, top + self.pitch)

    def keys(self, gray):
        return tuple(
            signature(gray[y + 1 : y + self.pitch - 1])
            for y in range(self.top, self.top + self.pitch * self.rows, self.pitch)
        )

    def digits(self, gray, i):
        x, y, r, b = self.box(i, 1)
        s = self.start
        advance = self.advance
        row = gray[y + 1 : b - 1]
        if np.any(row[:, x : s - 1] < 186) or np.any(
            row[:, s + self.length * advance + 2 : r] < 186
        ):
            raise Unclear("overflow")
        parts = []
        for j in range(self.length):
            start = s + j * advance
            patch = row[:, start + 1 : start + advance - 1]
            if np.count_nonzero(patch < 186) < 5:
                raise Unclear("partial number")
            parts.append(signature(patch))
        return tuple(parts)


class Index:
    """Votes from distinct rows only. No candidate labels go into the cache."""

    def __init__(self, reader, numbers, layout, stats, cancel):
        self.reader = reader
        self.numbers = numbers
        self.layout = layout
        self.stats = stats
        self.cancel = cancel
        self.counts = defaultdict(Counter)
        self.labels = {}

    def lookup(self, cells):
        return "".join(self.labels.get(key, "?") for key in cells)

    def add(self, gray, keys):
        pending = [(row, digits) for row, digits in keys if "?" in self.lookup(digits)]
        self.stats.cache_hits += len(keys) - len(pending)
        if not pending:
            return
        boxes = [self.layout.box(row, 1) for row, _ in pending]
        words = self.reader.read_all(gray, boxes, self.cancel)
        independent = []
        for i in range(0, len(boxes), 10):
            independent.extend(
                self.numbers.read(gray, boxes[i : i + 10], self.cancel, (22,))
            )
        self.stats.ocr_numbers += len(pending)
        for (_, patches), (value, p), other in zip(
            pending, words, independent, strict=True
        ):
            if (
                value != other[0][0]
                or len(value) != self.layout.length
                or not value.isdigit()
                or p < 0.9
                or other[0][1] < 0.7
            ):
                continue
            # A repeated digit from one row is a single observation.
            # Two labels for the same mark always trigger a conflict.
            for k, c in set(zip(patches, value, strict=True)):
                self.counts[k][c] += 1
        if len(self.counts) > 96:
            raise Unclear("digit budget")
        for k, c in self.counts.items():
            if len(c) != 1:
                raise Unclear("conflicting digits")
            digit, votes = c.most_common(1)[0]
            if votes >= 2:
                self.labels[k] = digit


class Search:
    """Locate a unique exact match with no click or inferred authorization."""

    def __init__(self, root=Path("models"), *, token_model=None):
        self.caption = CaptionReader(root / "window_caption.onnx")
        self.numbers = Numbers(root / "window_numbers.onnx")
        self.names = Names(token_model) if token_model else None
        self.stats = Stats()

    def locate(self, initial, query, move, cancel=lambda: False):
        self.stats = Stats()
        check(cancel)
        try:
            return self.search(initial, parse(query), move, cancel)
        except Unclear as ex:
            self.stats.reason = str(ex)
            return None

    read_names = staticmethod(read_names)

    def layout(self, gray, length, cancel):
        return Layout.detect(gray, self.caption, length, cancel)

    def search(self, initial, request, move, cancel):
        word, number, folder = request
        stats = self.stats
        gray = pixels(initial)
        layout = self.layout(gray, len(number), cancel)
        if word.isascii() != (layout.language == 0):
            raise Unclear("writing system")
        top = signature(gray[: layout.top])
        table = Index(self.caption, self.numbers, layout, stats, cancel)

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
                raise Unclear("resized")
            return frame

        if not np.array_equal(initial, ask("top")):
            raise Unclear("start")
        hashes = [signature(initial)]
        prev = layout.keys(gray)
        offset = 0
        possible = []
        unresolved = []
        while True:
            check(cancel)
            last = layout.rows
            # Some ListViews draw a final blank line when the inner border
            # consumes the last full row. Accept the blank only at the
            # independently verified bottom. It must contain no body ink.
            _, y, _, b = layout.box(last - 1, 0)
            if not np.any(gray[y:b] < 186):
                last -= 1
            eligible = [(i, layout.digits(gray, i)) for i in range(offset, last)]
            table.add(gray, eligible)
            for i, cells in eligible:
                read = table.lookup(cells)
                if "?" in read:
                    unresolved.append(cells)
                if not all(
                    a == "?" or a == b for a, b in zip(read, number, strict=True)
                ):
                    continue
                if len(possible) >= 96:
                    raise Unclear("candidate budget")
                _, y, _, b = layout.box(i, 0)
                possible.append((len(hashes) - 1, i, cells, gray[y : b + 1].copy()))
            stats.rows += len(eligible)
            if stats.rows > MAX_ROWS:
                raise Unclear("row budget")
            frame = ask("down")
            gray = pixels(frame)
            if signature(gray[: layout.top]) != top:
                raise Unclear("changed header")
            keys = layout.keys(gray)
            if keys == prev:
                # Stopping must mean a genuinely unchanged frame, including
                # faint marks and colour, then a confirmed bottom boundary.
                if (
                    len(hashes) == 1
                    or signature(frame) != hashes[-1]
                    or not np.array_equal(frame, ask("bottom"))
                ):
                    raise Unclear("end")
                break
            if last != layout.rows:
                raise Unclear("nonterminal blank")
            offset = overlap(prev, keys)
            prev = keys
            hashes.append(signature(frame))
        if any("?" in table.lookup(d) for d in unresolved):
            raise Unclear("unread")
        matches = []
        evidence = {}
        # Detect identical document rows by raw visual identity even if
        # recognition of the same name in a different context disagrees.
        repeated = set()
        seen = set()
        for _, _, cells, row in possible:
            if table.lookup(cells) != number:
                continue
            right = layout.columns[2 if folder else 1][2]
            pattern = signature(row[1 : layout.pitch, :right])
            if pattern in seen:
                repeated.add(pattern)
            seen.add(pattern)
        for j, i, cells, row in possible:
            if table.lookup(cells) != number:
                continue
            stats.candidates += 1
            boxes = [(x, 0, r, layout.pitch) for x, _, r, _ in layout.columns]
            confirm_number(row, boxes[1], number, self.caption, self.numbers, cancel)
            sig = signature(row[1 : layout.pitch, : boxes[0][2]])
            if sig not in evidence:
                evidence[sig] = next(
                    self.read_names(
                        row,
                        boxes[:1],
                        self.caption,
                        self.names,
                        layout.language,
                        cancel,
                    )
                )
                stats.checked_names += 1
            token = evidence[sig]
            if not token:
                raise Unclear("unverified name")
            if token != word:
                continue
            if folder:
                ident = self.caption.read_all(row, boxes[2:], cancel)[0][0]
                confirm_number(row, boxes[2], ident, self.caption, self.numbers, cancel)
                if ident != folder:
                    continue
            right = layout.columns[2 if folder else 1][2]
            if signature(row[1 : layout.pitch, :right]) in repeated:
                raise Unclear("duplicate")
            matches.append((j, i))
        if len(matches) != 1:
            raise Unclear("duplicate" if matches else "no exact match")
        j, i = matches[0]
        if j != len(hashes) - 1:
            for k in range(j + 1):
                frame = ask("down" if k else "top", True)
                if signature(frame) != hashes[k]:
                    raise Unclear("changed replay")
        if signature(frame) != hashes[j]:
            raise Unclear("stale")
        gray = pixels(frame)
        box = layout.box(i, 0)
        fresh = next(
            self.read_names(
                gray, [box], self.caption, self.names, layout.language, cancel
            )
        )
        if fresh != word:
            raise Unclear("name changed")
        confirm_number(
            gray, layout.box(i, 1), number, self.caption, self.numbers, cancel
        )
        if folder:
            confirm_number(
                gray, layout.box(i, 2), folder, self.caption, self.numbers, cancel
            )
        a, t, r, b = box
        ink = np.flatnonzero((gray[t:b, a:r] < 186).any(0))
        if not len(ink):
            raise Unclear("empty name")
        left = a + int(ink[0])
        right = a + int(ink[-1]) + 1
        check(cancel)
        stats.reason = "unique"
        return Selection(
            (left + right) // 2, (t + b) // 2, (left, t, right, b), signature(frame)
        )
