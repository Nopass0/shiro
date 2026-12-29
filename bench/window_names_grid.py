"""Long-list geometry for native Win32 rasters. No access outside the image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.window_names_read import Names
from bench.window_names_search import HEADERS, Layout, Search, mode
from shira.quick_ocr import check
from shira.window_list import Unclear, signature, spans
from shira.window_units import CaptionReader


def separators(gray):
    """A title divider must reach both ends of its heading, not just a serif."""
    w = gray.shape[1]
    dark = gray[:65] < 221
    lines = np.flatnonzero(dark.sum(1) > w * 0.82)
    if len(lines) != 1 or not 16 <= lines[0] < 60:
        raise Unclear("header rule")
    y = int(lines[0])
    edges = np.flatnonzero(dark[:y].all(0))
    edges = edges[(edges > 20) & (edges < w - 5)]
    if not len(edges):
        raise Unclear("columns")
    cuts = np.split(edges, np.flatnonzero(np.diff(edges) > 1) + 1)
    if len(cuts) not in (2, 3) or any(len(c) > 3 for c in cuts):
        raise Unclear("columns")
    left = [0] + [int(c[-1]) + 2 for c in cuts]
    right = [int(c[0]) - 1 for c in cuts] + [w]
    columns = [(a, 0, b, y) for a, b in zip(left, right, strict=True)]
    if len(columns) == 4:
        if (
            w - columns[3][0] >= 45
            or (gray[:y, columns[3][0] :] < 186).any()
            or (gray[y + 1 :, columns[3][0] :] < 186).any()
        ):
            raise Unclear("extra column")
        columns.pop()
    if any(b - a < 45 for a, _, b, _ in columns):
        raise Unclear("narrow column")
    return columns


def header_language(gray, columns, reader, extra, cancel):
    """Require all roles in order. A different recognized role always vetoes."""
    votes = [reader._read(gray, columns, cancel, height=h) for h in (22, 19, 25)]
    labels = tuple(mode(group, 0.90) for group in zip(*votes, strict=True))
    for index in range(3):
        recognized = {
            row[index][0] for row in votes if row[index][0] in HEADERS[0] + HEADERS[1]
        }
        if len(recognized) > 1:
            raise Unclear("conflicting title")
    if labels in HEADERS:
        return HEADERS.index(labels)
    if extra is None:
        raise Unclear("header")
    # A missing letter can be read as a numeral in monospace fonts. Only
    # one uncertain title is permitted. Never repair a swapped column.
    found = []
    for lang, wanted in enumerate(HEADERS):
        k = [j for j in range(3) if labels[j] != wanted[j]]
        if len(k) != 1:
            continue
        j = k[0]
        if any(
            v[j][0] in HEADERS[0] + HEADERS[1] for v in votes if v[j][0] != wanted[j]
        ):
            continue
        check(cancel)
        [confirm] = extra.read(gray, [columns[j]], lang=lang)
        if mode(confirm) == wanted[j]:
            found.append(lang)
    if len(found) != 1:
        raise Unclear("header")
    return found[0]


def step_width(profile, length):
    """Estimate aligned digit advance from repeated strokes, not whitespace."""
    axis = np.flatnonzero(profile)
    if not len(axis):
        raise Unclear("numbers")
    left, right = int(axis[0]), int(axis[-1]) + 1
    w = right - left
    mid = round(w / length)
    if mid < 4:
        raise Unclear("digit stride")
    v = np.pad(profile[left:right].astype(float), 2)
    scores = []
    for k in range(mid - 1, mid + 2):
        if abs(w - k * length) > k * 0.48:
            continue
        first = v[:-k] - v[:-k].mean()
        second = v[k:] - v[k:].mean()
        total = np.linalg.norm(first) * np.linalg.norm(second)
        scores.append(((first @ second) / total if total > 0 else 0, k))
    if not scores or max(scores)[0] < 0.5:
        raise Unclear("digit width")
    advance = max(scores)[1]
    return left + (w - length * advance) // 2, advance


@dataclass(frozen=True)
class Baseline(Layout):
    """Keep the whole overlap, aligning the cut at visible interline whitespace."""

    @classmethod
    def read(cls, gray, reader, extra, length, cancel):
        cols = separators(gray)
        language = header_language(gray, cols, reader, extra, cancel)
        start = cols[0][3] + 1
        ink = gray[start:] < 186
        left, _, right, _ = cols[1]
        column = ink[:, left:right]
        marks = spans(column.sum(1) >= 2)
        marks = marks[np.diff(marks).ravel() >= 6]
        if len(marks) < 6:
            raise Unclear("bands")
        pitch = round(float(np.median(np.diff(marks[:, 0]))))
        if not 15 <= pitch <= 54:
            raise Unclear("pitch")
        count = len(ink) // pitch
        if not 6 <= count <= 48 or not count <= len(marks) <= count + 1:
            raise Unclear("count")
        offsets = marks[:count, 0] - np.arange(count) * pitch
        if (
            offsets.min() < 0
            or offsets.max() > pitch * 0.48
            or np.ptp(offsets) > pitch * 0.20
        ):
            raise Unclear("uneven")
        # A lower stroke (р, у, g) can fall just after the nominal
        # bottom of a row. Measure the unconditional gap over all rows
        # before the first digit baseline, including name and folder ink.
        active = ink[: pitch * count].reshape(count, pitch, -1).any((0, 2))
        gap = spans(~active[: int(offsets.min())])
        gap = [(int(a), int(b)) for a, b in gap if b - a >= 2]
        if len(gap) != 1:
            raise Unclear("row boundaries")
        low, high = gap[0]
        # Preserve any descenders and the same row count at the bottom.
        # When the next row is clipped, avoid indexing its text.
        phase = min((low + high) // 2, len(ink) % pitch)
        if phase < low:
            raise Unclear("clipped descent")
        profile = column[phase : phase + pitch * count].sum(0)
        origin, advance = step_width(profile, length)
        if not pitch * 0.25 <= advance <= pitch * 0.82 or origin < 1:
            raise Unclear("width")
        return cls(
            start + phase,
            pitch,
            count,
            tuple(cols),
            left + origin,
            advance,
            length,
            language,
        )

    def keys(self, gray):
        ends = self.top + self.pitch * self.rows
        return tuple(
            signature(gray[y : y + self.pitch])
            for y in range(self.top, ends, self.pitch)
        )


def multiscale(gray, boxes, caption, small, lang, cancel):
    """Read independently in both networks, retaining full spellings."""
    # No one-pixel heuristic here. The interline whitespace is established
    # already. Every model sees the full, unchanged isolated row.
    check(cancel)
    first = (19, 22, 25)
    more = (17, 20, 23, 27)
    cap = [caption._read(gray, boxes, cancel, height=h) for h in first + more]
    words = [mode(group, 0.90) for group in zip(*cap, strict=True)]
    if small is None:
        yield from words
        return
    a = small.read(gray, boxes, first, lang=lang)
    check(cancel)
    b = small.read(gray, boxes, more, lang=lang)
    for old, left, right in zip(words, a, b, strict=True):
        token = mode(left + right)
        yield token if old and token.replace("ё", "е") == old else ""


class GridSearch(Search):
    """Specialize fixed column geometry without changing number vetoes."""

    def __init__(self, root=Path("models"), *, token_model=None):
        super().__init__(root, token_model=token_model)
        self.general = self.caption
        # Pick one number reader for the entire run. Never retry a conflicting
        # reading with another network. Both paired arms use the same headers.
        self.caption = CaptionReader(root / "window_table.onnx")
        self.titles = self.names or Names(root / "window_names.onnx")

    def layout(self, gray, length, cancel):
        return Baseline.read(gray, self.general, self.titles, length, cancel)

    def read_names(self, gray, boxes, _numeric, small, lang, cancel):
        return multiscale(gray, boxes, self.general, small, lang, cancel)
